import numojo as nm
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer
from std.math import nan, inf, isnan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.feature_selection import VarianceThreshold
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler

def check[dtype: DType]() raises:
    var X = nm.zeros[dtype](nm.Shape(3, 4))
    var data: List[Int] = [0, 2, 0, 3, 0, 1, 4, 3, 0, 1, 1, 3]
    for i in range(12):
        X.unsafe_set(i, SIMD[dtype, 1](data[i]))
    var selector = VarianceThreshold[dtype]()
    with assert_raises():
        _ = selector.get_support()
    selector.fit_named(X, None, [String("a"), String("b"), String("c"), String("d")])
    assert_equal(selector.n_features_in_(), 4)
    assert_equal(selector.get_feature_names_out()[0], "b")
    assert_equal(selector.get_feature_names_out(List[String]()), ["b", "c"])
    with assert_raises(contains="ValueError: input_features is not equal to feature_names_in_"):
        _ = selector.get_feature_names_out(Optional[List[String]](List[String]()))
    with assert_raises(contains="ValueError: input_features is not equal to feature_names_in_"):
        _ = selector.get_feature_names_out(Optional[List[String]](["bad", "b", "c", "d"]))
    var composer = ColumnTransformer(
        ColumnEntry[VarianceThreshold[dtype], dtype]("variance", VarianceThreshold[dtype](), [3, 2, 0, 1]),
    )
    assert_equal(composer.fit_transform(X).shape[1], 2)
    assert_equal(composer.get_feature_names_out(), ["variance__x2", "variance__x1"])
    assert_equal(
        composer.get_feature_names_out(Optional[List[String]](["a", "b", "c", "d"])),
        ["variance__c", "variance__b"],
    )
    var snapshot = selector.copy()
    assert_equal(selector.get_support(True)[List[Int]][1], 2)
    var selected: nm.NDArray[dtype] = selector.transform(X)
    assert_equal(selected.shape[1], 2)
    assert_equal(selected.unsafe_get(3), 4)
    var restored: nm.NDArray[dtype] = selector.inverse_transform(selected)
    assert_equal(restored.unsafe_get(3), 0)
    assert_equal(restored.unsafe_get(6), 4)
    var variances: nm.NDArray[DType.float64] = selector.variances_()
    variances.unsafe_set(2, -1)
    assert_true(selector.variances_().unsafe_get(2) > 0)
    var duplicate = clone(selector)
    assert_false(duplicate.__sklearn_is_fitted__())
    _ = selector.set_params(threshold=0.4)
    assert_equal(selector.transform(X).shape[1], 1)
    _ = selector.set_params(threshold=100)
    assert_equal(snapshot.get_feature_names_out(), ["b", "c"])
    assert_equal(len(selector.get_feature_names_out()), 0)
    assert_equal(selector.transform(X).shape[1], 0)
    _ = selector.set_params(threshold=0)
    var constant = nm.ones[dtype](nm.Shape(3, 4))
    with assert_raises():
        _ = selector.fit(constant)
    assert_equal(selector.get_support(True)[List[Int]][1], 2)
    X.unsafe_set(0, nan[dtype]())
    X.unsafe_set(4, nan[dtype]())
    X.unsafe_set(8, nan[dtype]())
    X.unsafe_set(1, nan[dtype]())
    _ = selector.fit(X)
    assert_true(isnan(selector.variances_().unsafe_get(0)))
    assert_equal(selector.get_support(True)[List[Int]][0], 2)
    X.unsafe_set(2, nan[dtype]())
    assert_true(isnan(selector.transform(X).unsafe_get(0)))
    with assert_raises():
        _ = selector.inverse_transform(selector.transform(X))
    X.unsafe_set(0, inf[dtype]())
    with assert_raises():
        _ = selector.fit(X)
    with assert_raises():
        _ = selector.transform(X)
    var empty = nm.zeros[dtype](nm.Shape(0, 4))
    with assert_raises():
        _ = selector.fit(empty)
    var single = nm.ones[dtype](nm.Shape(1, 4))
    with assert_raises():
        _ = selector.fit(single)
    var invalid = VarianceThreshold[dtype](-1)
    with assert_raises():
        _ = invalid.fit(constant)
    _ = invalid.set_params(threshold=nan[DType.float64]())
    with assert_raises():
        _ = invalid.fit(constant)
    var two = nm.zeros[dtype](nm.Shape(2, 1))
    two.unsafe_set(1, 1)
    var equality = VarianceThreshold[dtype](0.25)
    with assert_raises():
        _ = equality.fit(two)
    _ = equality.set_params(threshold=0.24)
    assert_equal(equality.fit_transform(two).shape[1], 1)

def fit_configured[E: ConfigurableTransformOutput](
    mut selector: E, X: E.Input,
) raises -> E.TransformOutput where conforms_to(E.Target, Deinitable):
    _ = selector.set_output(transform="table")
    return selector.fit_transform_output(X)

def labeled[E: LabeledTransformer](selector: E, X: E.Input) raises -> E.LabeledOutput:
    return selector.transform_table(X)

def check_output[dtype: DType]() raises:
    comptime Matrix = nm.NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var X = nm.array[dtype]([0, 2, 0, 3, 0, 1, 4, 3, 0, 1, 1, 3], [3, 4])
    var named = Table(X, ["a", "b", "c", "d"])
    var renamed = Table(X, ["a", "c", "b", "d"])
    var selector = VarianceThreshold[dtype]()
    with assert_raises(contains="NotFittedError"):
        _ = selector.transform_output(named)
    var raw = selector.fit_transform_output(X)
    assert_true(raw.isa[Matrix]())
    var generated = fit_configured(selector, X)
    assert_equal(generated[Table].schema().names, ["x1", "x2"])
    assert_equal(selector.fit_transform_table(X).schema().names, ["x1", "x2"])
    assert_equal(labeled(selector, X).schema().names, ["x1", "x2"])
    var output = selector.fit_transform_output(named)
    assert_equal(output[Table].schema().names, ["b", "c"])
    assert_equal(selector.feature_names_in_(), ["a", "b", "c", "d"])
    assert_equal(selector.fit_transform_table(named).schema().names, ["b", "c"])
    assert_equal(selector.transform_table(named).values().unsafe_get(3), 4)
    assert_equal(selector.transform(X).unsafe_get(3), 4)
    with assert_raises(contains="feature names"):
        _ = selector.transform_output(renamed)
    with assert_raises(contains="output must be"):
        _ = selector.set_output(transform="pandas")
    _ = selector.set_output()
    assert_true(selector.transform_output(X).isa[Table]())
    var cloned = clone(selector)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.fit_transform_output(named)[Table].schema().names, ["b", "c"])
    _ = selector.set_params(threshold=100)
    var empty = selector.transform_output(named)
    assert_equal(empty[Table].rows(), 3)
    assert_equal(len(empty[Table].schema().names), 0)
    assert_equal(empty[Table].values().shape[1], 0)
    _ = selector.set_output(transform="default")
    with assert_raises(contains="feature names"):
        _ = selector.transform_output(renamed)
    assert_true(selector.transform_output(named).isa[Matrix]())
    assert_equal(output[Table].schema().names, ["b", "c"])

    var pipeline = make_pipeline(MinMaxScaler[dtype](), VarianceThreshold[dtype]())
    var training = pipeline.set_output(transform="table").fit_transform_output(X)
    assert_equal(training[Table].schema().names, ["x1", "x2"])
    assert_equal(pipeline.transform_output(X)[Table].values().shape[1], 2)

def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_output[DType.float32]()
    check_output[DType.float64]()
    print("variance selector contracts passed")
