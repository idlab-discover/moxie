import numojo as nm
from std.math import isnan, abs
from std.testing import assert_equal, assert_false, assert_true, assert_raises
from moxie import clone
from moxie.base import ConfigurableTransformOutput, LabeledTransformer
from moxie.compose import ColumnTable
from moxie.impute import KNNImputer
from moxie.impute._plumbing import MissingValue
from moxie.neighbors._contracts import DenseMetric
from moxie.neighbors._distance import Metric
from moxie.neighbors._query_engine import NeighborWeights


struct Ones(NeighborWeights):
    def __init__(out self):
        pass
    def apply(self, distances: nm.NDArray[DType.float64], offsets: List[Int]) raises -> nm.NDArray[DType.float64]:
        return nm.ones[DType.float64](nm.Shape(distances.shape[0]))


struct WrongWeights(NeighborWeights):
    def __init__(out self):
        pass
    def apply(self, distances: nm.NDArray[DType.float64], offsets: List[Int]) raises -> nm.NDArray[DType.float64]:
        return nm.ones[DType.float64](nm.Shape(1, distances.shape[0]))


struct L1(DenseMetric):
    comptime dtype = DType.float64
    def __init__(out self):
        pass
    def validate_features(self, n_features: Int) raises:
        pass
    def distance(self, x: nm.NDArray[DType.float64], i: Int, y: nm.NDArray[DType.float64], j: Int) raises -> Float64:
        var total = Float64(0)
        for col in range(x.shape[1]):
            var a = x.unsafe_get(i * Int(x.strides[0]) + col * Int(x.strides[1]))
            var b = y.unsafe_get(j * Int(y.strides[0]) + col * Int(y.strides[1]))
            if not isnan(a) and not isnan(b): total += abs(a-b)
        return total


def check[dtype: DType]() raises:
    var X = nm.zeros[dtype](nm.Shape(4, 3))
    var data: List[Float64] = [1, 2, -1, 3, 4, 3, -1, 6, 5, 8, 8, 7]
    for i in range(12): X.unsafe_set(i, data[i].cast[dtype]())
    var model = KNNImputer[dtype](n_neighbors=2, missing_values=MissingValue[dtype](-1), copy=False)
    with assert_raises(): _ = model.transform(X)
    var output = model.fit_transform(X)
    assert_equal(output.unsafe_get(2), SIMD[dtype, 1](4))
    assert_equal(output.unsafe_get(6), SIMD[dtype, 1](5.5))
    assert_equal(X.unsafe_get(2), SIMD[dtype, 1](-1))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().n_neighbors, 2)
    var fitted_copy = model.copy()
    X.unsafe_set(5, 99)
    assert_equal(model.transform(X).unsafe_get(2), SIMD[dtype, 1](4))
    assert_equal(fitted_copy.transform(X).unsafe_get(2), SIMD[dtype, 1](4))
    _ = model.set_params(n_neighbors=1)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(): _ = model.transform(X)
    var invalid = KNNImputer[dtype](n_neighbors=0)
    with assert_raises(): _ = invalid.fit(X)
    _ = invalid.set_params(n_neighbors=1, metric="euclidean")
    with assert_raises(): _ = invalid.fit(X)
    _ = invalid.set_params(metric="nan_euclidean", weights="invalid")
    with assert_raises(): _ = invalid.fit(X)

    # A globally nearest row lacks the target. Select eligible donors first.
    var train = nm.zeros[dtype](nm.Shape(4, 3))
    var rows: List[Float64] = [-1, 0, -1, 100, 0.125, -1, 10, 10, -1, 20, 20, -1]
    for i in range(12): train.unsafe_set(i, rows[i].cast[dtype]())
    var query = nm.zeros[dtype](nm.Shape(1, 3))
    query.unsafe_set(0, -1)
    query.unsafe_set(2, 42)
    _ = model.set_params(add_indicator=True)
    var names: List[String] = ["a", "b", "empty"]
    model.fit_named(train, names)
    names[0] = "changed"
    assert_equal(model.get_feature_names_out(), [String("a"), String("b"), String("missingindicator_a"), String("missingindicator_empty")])
    with assert_raises(): _ = model.get_feature_names_out(names.copy())
    var predicted = model.transform(query)
    assert_equal(predicted.shape[1], 4)
    assert_equal(predicted.unsafe_get(0), SIMD[dtype, 1](100))
    assert_equal(predicted.unsafe_get(2), SIMD[dtype, 1](1))
    assert_equal(predicted.unsafe_get(3), SIMD[dtype, 1](0))
    _ = model.set_params(keep_empty_features=True)
    _ = model.fit(train)
    predicted = model.transform(query)
    assert_equal(predicted.shape[1], 5)
    assert_equal(predicted.unsafe_get(2), SIMD[dtype, 1](0))
    assert_equal(model.get_feature_names_out(), [String("x0"), String("x1"), String("missingindicator_x0"), String("missingindicator_x2")])
    var bad = nm.full[dtype](nm.Shape(1, 3), Float64("inf").cast[dtype]())
    with assert_raises(): _ = model.fit(bad)
    assert_true(model.__sklearn_is_fitted__())
    with assert_raises(): _ = model.transform(bad)
    var wrong = nm.zeros[dtype](nm.Shape(1, 2))
    with assert_raises(): _ = model.transform(wrong)
    var empty = nm.full[dtype](nm.Shape(2, 3), SIMD[dtype, 1](-1))
    _ = model.set_params(keep_empty_features=False, add_indicator=False)
    assert_equal(model.fit_transform(empty).shape[1], 0)
    _ = model.set_params(keep_empty_features=True)
    var zeros = model.fit_transform(empty)
    for i in range(zeros.size): assert_equal(zeros.unsafe_get(i), SIMD[dtype, 1](0))
    # Equal-distance boundaries deterministically select the first fitted donor.
    var tied = nm.zeros[dtype](nm.Shape(3, 2))
    tied.unsafe_set(0, 10)
    tied.unsafe_set(2, 20)
    tied.unsafe_set(4, 30)
    var many = nm.zeros[dtype](nm.Shape(257, 2))
    for i in range(257): many.unsafe_set(2 * i, -1)
    _ = model.set_params(keep_empty_features=False)
    _ = model.fit(tied)
    assert_false(Bool(model.feature_names_in_))
    var batched = model.transform(many)
    for i in range(257): assert_equal(batched.unsafe_get(2 * i), SIMD[dtype, 1](10))
    var reversed = many.view_with_layout(nm.Shape(257, 2), nm.Strides(-2, 1), 512)
    assert_equal(model.transform(reversed).unsafe_get(0), SIMD[dtype, 1](10))
    # Negative strides and offsets retain logical row/column access.
    var view = train.view_with_layout(nm.Shape(3, 3), nm.Strides(-3, 1), 9)
    _ = model.fit(view)
    assert_equal(model.transform(query).unsafe_get(0), SIMD[dtype, 1](100))


def check_integer_promotion() raises:
    var X = nm.zeros[DType.int32](nm.Shape(4, 3))
    var data: List[Int32] = [1, 2, -1, 3, 4, 3, -1, 6, 5, 8, 8, 7]
    for i in range(len(data)):
        X.unsafe_set(i, data[i])
    var model = KNNImputer(n_neighbors=2, missing_values=MissingValue[DType.float64](-1))
    var output: nm.NDArray[DType.float64] = model.fit_transform(X)
    assert_equal(output.shape[0], 4)
    assert_equal(output.shape[1], 3)
    assert_equal(output.unsafe_get(2), Float64(4))
    assert_equal(output.unsafe_get(6), Float64(5.5))
    assert_equal(X.unsafe_get(2), Int32(-1))
    var refit = clone(model)
    with assert_raises():
        _ = refit.transform(X)
    assert_equal(refit.fit(X).transform(X).unsafe_get(6), Float64(5.5))
    var names: List[String] = ["first", "second", "third"]
    refit.fit_named(X, names)
    assert_equal(refit.feature_names_in_.value(), names)
    assert_equal(refit.transform_table(X).schema().names, names)
    with assert_raises(contains="ValueError: feature_names has 1 entries for 3 features"):
        refit.fit_named(X, ["wrong"])
    assert_equal(refit.feature_names_in_.value(), names)
    var empty = nm.zeros[DType.int32](nm.Shape(4, 0))
    with assert_raises():
        _ = refit.fit(empty)
    assert_equal(refit.transform(X).unsafe_get(6), Float64(5.5))
    var complete = nm.ones[DType.uint16](nm.Shape(2, 2))
    assert_equal(refit.fit(complete).transform(complete).shape[1], 2)
    assert_false(Bool(refit.feature_names_in_))
    print("PASS: KNN integer input promotes to Float64")


def fit_labeled[E: LabeledTransformer](
    mut model: E, X: E.Input,
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return model.fit_transform_table(X)


def fit_selected[E: ConfigurableTransformOutput](
    mut model: E, X: E.Input, y: Optional[E.Target] = None,
) raises -> E.TransformOutput:
    return model.fit_transform_output(X, y)


def check_selected_output[dtype: DType]() raises:
    comptime Array = nm.NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var nan = Float64("nan").cast[dtype]()
    var X = nm.array[dtype]([1, nan, 3, 4], [2, 2])
    var named = Table(X, ["height", "width"])
    var reordered = Table(X, ["width", "height"])
    var model = KNNImputer[dtype](n_neighbors=1, add_indicator=True)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(named)
    var initial = fit_selected(model, X)
    assert_true(initial.isa[Array]())
    assert_equal(initial[Array].unsafe_get(1), 4)

    var labeled = model.set_output(transform="table").set_output().transform_output(X)
    assert_equal(labeled[Table].schema().names, ["x0", "x1", "missingindicator_x1"])
    with assert_raises(contains="KNNImputer output"):
        _ = model.set_output(transform="pandas")
    var fitted = model.fit_transform_output(named)
    assert_equal(fitted[Table].schema().names, ["height", "width", "missingindicator_width"])
    assert_equal(fitted[Table].values().unsafe_get(1), 4)
    assert_true(isnan(X.unsafe_get(1)))
    assert_equal(model.transform(X).unsafe_get(1), 4)
    var copied = model.copy()
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.set_params(n_neighbors=2).fit_transform_output(named).isa[Table]())

    _ = model.set_output(transform="default")
    assert_true(copied.transform_output(named).isa[Table]())
    assert_true(model.transform_output(named).isa[Array]())
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_output(reordered)
    assert_equal(model.transform_table(named).schema().names, fitted[Table].schema().names)
    print("PASS: KNN runtime output selection, clone, copy, and named replay", dtype)


def check_labeled[dtype: DType]() raises:
    var nan = Float64("nan").cast[dtype]()
    var X = nm.array[dtype]([1, nan, 3, nan], [2, 2])
    var names: List[String] = ["height", "empty"]
    var table = ColumnTable(X, names)
    var model = KNNImputer[dtype](keep_empty_features=True, add_indicator=True, copy=False)
    with assert_raises():
        _ = model.transform_table(X)
    with assert_raises():
        _ = model.transform(table)

    var fitted = model.fit_transform_table(table)
    assert_equal(fitted.schema().names, ["height", "empty", "missingindicator_empty"])
    for storage in fitted.schema().dtypes:
        assert_equal(storage, String(dtype))
    assert_equal(model.get_feature_names_out(), ["height", "missingindicator_empty"])
    assert_equal(fitted.values().unsafe_get(1), 0)
    assert_equal(fitted.values().unsafe_get(2), 1)
    assert_true(isnan(table.values().unsafe_get(1)))
    fitted.values().unsafe_set(0, 99)
    assert_equal(model.transform_table(X).values().unsafe_get(0), 1)

    var reordered = ColumnTable(X, [String("empty"), String("height")])
    with assert_raises():
        _ = model.transform_table(reordered)
    with assert_raises():
        _ = model.transform(reordered)
    var mixed = ColumnTable(X, names)
    mixed.add_strings("label", [String("left"), String("right")])
    with assert_raises():
        _ = model.fit_transform_table(mixed)
    assert_equal(model.get_feature_names_out(), ["height", "missingindicator_empty"])
    var cloned = model.__sklearn_clone__()
    assert_false(Bool(cloned.feature_names_in_))
    with assert_raises():
        _ = cloned.transform(table)

    var collision = ColumnTable(X, [String("missingindicator_empty"), String("empty")])
    with assert_raises():
        _ = model.fit_transform_table(collision)
    assert_equal(fit_labeled(model, X).schema().names, ["x0", "x1", "missingindicator_x1"])
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.transform_table(table).schema().names, ["x0", "x1", "missingindicator_x1"])

    var empty = nm.full[dtype](nm.Shape(2, 1), nan)
    var drop = KNNImputer[dtype]()
    var zero_columns = drop.fit_transform_table(empty)
    assert_equal(zero_columns.rows(), 2)
    assert_equal(len(zero_columns.schema().names), 0)


def check_inplace[dtype: DType]() raises:
    var train = nm.array[dtype]([1, -1, 0, 9, 20, 1, 1, 30, 2], [3, 3])
    var backing = nm.array[dtype](
        [99, 8, 99, 7, 99, 6, 99, -1, 99, -1, 99, 0], [2, 6],
    )
    var view = backing.view_with_layout(nm.Shape(2, 3), nm.Strides(-6, 2), 7)
    var model = KNNImputer[dtype](n_neighbors=1, missing_values=MissingValue[dtype](-1))
    with assert_raises(contains="NotFittedError"):
        model.transform_inplace(view)
    _ = model.fit(train)
    var wrong = nm.zeros[dtype](nm.Shape(1, 2))
    with assert_raises():
        model.transform_inplace(wrong)
    with assert_raises(contains="writable array"):
        model.transform_inplace(view)
    view.flags.WRITEABLE = True
    var expected = model.transform(view)
    assert_equal(backing.unsafe_get(7), -1)
    assert_equal(backing.unsafe_get(9), -1)
    model.transform_inplace(view)
    # Filling the first feature must not affect the distances for the second.
    assert_equal(backing.unsafe_get(7), 1)
    assert_equal(backing.unsafe_get(9), 20)
    for row in range(2):
        for col in range(3):
            assert_equal(view.unsafe_get(-6 * row + 2 * col), expected.unsafe_get(3 * row + col))
    for i in range(0, backing.size, 2):
        assert_equal(backing.unsafe_get(i), 99)

    var invalid = nm.array[dtype]([-1, 0, 0, 0, Float64("inf").cast[dtype](), 0], [2, 3])
    with assert_raises():
        model.transform_inplace(invalid)
    assert_equal(invalid.unsafe_get(0), -1)

    var fit_empty = nm.array[dtype]([1, -1, 0, 2, -1, 1], [2, 3])
    var query = nm.array[dtype]([1, 42, 0], [1, 3])
    _ = model.fit(fit_empty)
    with assert_raises(contains="all features retained"):
        model.transform_inplace(query)
    assert_equal(query.unsafe_get(1), 42)
    _ = model.set_params(keep_empty_features=True, add_indicator=True).fit(fit_empty)
    with assert_raises(contains="add_indicator=False"):
        model.transform_inplace(query)
    assert_equal(query.unsafe_get(1), 42)
    _ = model.set_params(add_indicator=False).fit(fit_empty)
    model.transform_inplace(query)
    assert_equal(query.unsafe_get(1), 0)


def main() raises:
    check_integer_promotion()
    check[DType.float32]()
    check[DType.float64]()
    check_labeled[DType.float32]()
    check_labeled[DType.float64]()
    check_selected_output[DType.float32]()
    check_selected_output[DType.float64]()
    check_inplace[DType.float32]()
    check_inplace[DType.float64]()
    var integer = nm.array[DType.int32]([1, -1, 3, 4], [2, 2])
    var labeled_integer = KNNImputer(missing_values=MissingValue[DType.float64](-1))
    var promoted: ColumnTable[DType.float64] = labeled_integer.fit_transform_table(integer)
    assert_equal(promoted.values().unsafe_get(1), Float64(4))
    assert_equal(labeled_integer.transform_table(integer).schema().names, ["x0", "x1"])
    var selected_integer = labeled_integer.set_output(transform="table").fit_transform_output(integer)
    assert_equal(selected_integer[ColumnTable[DType.float64]].values().unsafe_get(1), 4)
    var default_integer = labeled_integer.set_output(transform="default").transform_output(integer)
    assert_equal(default_integer[nm.NDArray[DType.float64]].unsafe_get(1), 4)
    # Reciprocal overflow must use sklearn's exact-match weighting convention.
    var tiny = nm.zeros[DType.float32](nm.Shape(2, 2))
    tiny.unsafe_set(0, 2)
    tiny.unsafe_set(1, Float32(1e-40))
    tiny.unsafe_set(2, 6)
    tiny.unsafe_set(3, Float32(2e-40))
    var tiny_query = nm.zeros[DType.float32](nm.Shape(1, 2))
    tiny_query.unsafe_set(0, Float64("nan").cast[DType.float32]())
    var tiny_model = KNNImputer[DType.float32](weights="distance", n_neighbors=2)
    _ = tiny_model.fit(tiny)
    assert_equal(tiny_model.transform(tiny_query).unsafe_get(0), Float32(4))
    var X = nm.zeros[DType.float64](nm.Shape(3, 2))
    X.unsafe_set(0, 2)
    X.unsafe_set(2, 4)
    X.unsafe_set(4, 8)
    X.unsafe_set(5, Float64("nan"))
    var query = nm.full[DType.float64](nm.Shape(1, 2), Float64("nan"))
    query.unsafe_set(1, 0)
    # Builtin uniform ignores NaN distance; custom ones deliberately includes it.
    var uniform = KNNImputer(n_neighbors=3)
    _ = uniform.fit(X)
    assert_equal(uniform.transform(query).unsafe_get(0), Float64(3))
    var custom = KNNImputer[DType.float64, Metric[DType.float64], Ones](n_neighbors=3, weights="callable", weights_callback=Ones())
    _ = custom.fit(X)
    assert_equal(custom.transform(query).unsafe_get(0), Float64(14)/3)
    var wrong = KNNImputer[DType.float64, Metric[DType.float64], WrongWeights](weights="callable", weights_callback=WrongWeights())
    _ = wrong.fit(X)
    with assert_raises(): _ = wrong.transform(query)
    query.unsafe_set(1, Float64("nan"))
    assert_equal(uniform.transform(query).unsafe_get(0), Float64(14)/3)
    var metric = KNNImputer[DType.float64, L1](metric="callable", metric_callback=L1(), n_neighbors=3)
    _ = metric.fit(X)
    assert_equal(metric.transform(query).unsafe_get(0), Float64(14)/3)
    print("PASS: KNN donors, ownership, lifecycle, callbacks, names, empty features and labeled output")
