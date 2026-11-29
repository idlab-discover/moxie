import numojo as nm
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.impute import IntegerSimpleImputer
from moxie.impute._plumbing import MissingValue
from std.testing import assert_equal, assert_false, assert_raises


def fit_output[E: ConfigurableTransformOutput](
    mut model: E, X: E.Input,
) raises -> E.TransformOutput where conforms_to(E.Target, Deinitable):
    return model.set_output(transform="table").fit_transform_output(X)


def fit_table[E: LabeledTransformer](
    mut model: E, X: E.Input,
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return model.fit_transform_table(X)


def emit_array[dtype: DType](values: nm.NDArray[dtype], names: List[String] = []) raises:
    print(values.shape[0], values.shape[1], String(dtype), len(names))
    for name in names:
        print(name)
    for i in range(values.size):
        print(values.unsafe_get(i))


def emit[dtype: DType](
    values: IntegerSimpleImputer[dtype].Transformed, names: List[String] = [],
) raises:
    if values.isa[nm.NDArray[dtype]]():
        emit_array(values[nm.NDArray[dtype]], names)
    else:
        emit_array(values[nm.NDArray[DType.float64]], names)


def check[dtype: DType]() raises:
    comptime Estimator = IntegerSimpleImputer[dtype]
    comptime Array = nm.NDArray[dtype]
    var X = nm.array[dtype]([1, 0, 0, 4, 2, 0, 0, 7, 0], [3, 3])
    var query = nm.array[dtype]([0, 5, 3, 9, 0, 0], [2, 3])
    var names: List[String] = ["first", "second", "empty"]
    var model = Estimator(
        strategy="most_frequent", missing_values=MissingValue[dtype](0),
        add_indicator=True, copy=False,
    )
    with assert_raises():
        _ = model.transform_output(X)
    emit[dtype](model.fit_transform_output(X)[Estimator.Transformed])
    model.fit_named(X, names)
    _ = model.set_output(transform="table")
    _ = model.set_output()
    with assert_raises():
        _ = model.set_output(transform="pandas")
    var named = model.transform_output(query)[Estimator.LabeledOutput].copy()
    emit[dtype](named.values, named.names)
    named.names[0] = "changed"
    named.values[Array].unsafe_set(0, 99)
    assert_equal(model.get_feature_names_out()[0], "first")
    assert_equal(model.transform_table(query).values[Array].unsafe_get(0), 1)
    assert_equal(query.unsafe_get(0), 0)
    assert_equal(model.transform(query)[Array].shape[1], 5)

    var copied = model.copy()
    assert_equal(copied.transform_output(query)[Estimator.LabeledOutput].names[0], "first")
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var generated = fresh.fit_transform_output(X)
    emit[dtype](generated[Estimator.LabeledOutput].values, generated[Estimator.LabeledOutput].names)

    _ = model.set_params(strategy="mean", add_indicator=False)
    assert_false(model.__sklearn_is_fitted__())
    var promoted = model.fit_transform_output(X)
    emit[dtype](promoted[Estimator.LabeledOutput].values, promoted[Estimator.LabeledOutput].names)
    _ = model.set_output(transform="default")
    emit[dtype](model.transform_output(query)[Estimator.Transformed])
    var labeled = fit_table(model, query)
    emit[dtype](labeled.values, labeled.names)

    var empty = nm.zeros[dtype](nm.Shape(2, 1))
    var zero_width = fit_output(model, empty)
    emit[dtype](zero_width[Estimator.LabeledOutput].values, zero_width[Estimator.LabeledOutput].names)

    var collision = Estimator(missing_values=MissingValue[dtype](0), add_indicator=True)
    collision.fit_named(X, [String("first"), "missingindicator_first", "empty"])
    with assert_raises():
        _ = collision.transform_table(X)


def main() raises:
    check[DType.int8]()
    check[DType.int16]()
    check[DType.int32]()
    check[DType.int64]()
    check[DType.uint8]()
    check[DType.uint16]()
    check[DType.uint32]()
    check[DType.uint64]()

    var X = nm.zeros[DType.uint64](nm.Shape(2, 1))
    var max_value = UInt64(18446744073709551615)
    X.unsafe_set(0, max_value)
    var model = IntegerSimpleImputer[DType.uint64](
        strategy="constant", fill_value=max_value, missing_values=MissingValue[DType.uint64](0),
    )
    var labeled = model.fit_transform_table(X)
    emit[DType.uint64](labeled.values, labeled.names)
