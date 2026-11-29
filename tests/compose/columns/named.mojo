"""Native table ownership, schema, selection and fitted name alignment contracts."""
from moxie.compose import ColumnTransformer, ColumnEntry, ColumnTable, ColumnKey, make_column_selector, NoTransformer
from moxie.base import clone
from numojo import Shape, zeros
from std.testing import assert_equal, assert_false, assert_raises


def main() raises:
    var X = zeros[DType.float64](Shape(3, 3))
    for i in range(3):
        for j in range(3):
            X.unsafe_set(i * 3 + j, Float64(10 * i + j))
    var names: List[String] = ["age", "income", "unused"]
    var table = ColumnTable(X, names)
    X.unsafe_set(0, 99)
    names[0] = "changed"
    assert_equal(Float64(table.values().unsafe_get(0)), 0.0)
    assert_equal(table.schema().names[0], "age")
    var keys: List[String] = ["income", "age"]
    var model = ColumnTransformer(ColumnEntry("selected", "passthrough", keys.copy()))
    var output = model.fit_transform(table)
    assert_equal(Float64(output.unsafe_get(0)), 1.0)
    assert_equal(model.feature_names_in_.value()[0], "age")
    assert_equal(model.get_feature_names_out()[0], "selected__income")
    var reordered = zeros[DType.float64](Shape(3, 2))
    for i in range(3):
        reordered.unsafe_set(i * 2, Float64(10 * i + 1))
        reordered.unsafe_set(i * 2 + 1, Float64(10 * i))
    var unseen = ColumnTable(reordered, keys)
    var result = model.transform(unseen)
    for i in range(3):
        for j in range(2):
            assert_equal(Float64(result.unsafe_get(i * 2 + j)), Float64(output.unsafe_get(i * 2 + j)))
    var bad: List[String] = ["income", "unknown"]
    with assert_raises():
        _ = model.transform(ColumnTable(reordered, bad))
    var wrong: List[String] = ["wrong", "income", "unused"]
    with assert_raises():
        _ = model.get_feature_names_out(wrong)
    var copied = clone(model)
    assert_false(Bool(copied.feature_names_in_))
    var raw = ColumnTransformer(ColumnEntry("a", "passthrough", [0]))
    _ = raw.fit(table)
    var labeled = raw.fit_transform_table(X)
    assert_false(Bool(raw.feature_names_in_))
    assert_equal(labeled.schema().names[0], "a__x0")
    assert_equal(labeled.values().unsafe_get(0), Float64(99))
    assert_equal(raw.transform_table(X).schema().names, labeled.schema().names)
    raw.set_transformer[NoTransformer[]]("a", "drop")
    var empty = raw.fit_transform_table(X)
    assert_equal(empty.rows(), 3)
    assert_equal(empty.values().shape[1], 0)
    assert_equal(len(empty.schema().names), 0)
    assert_equal(raw.transform_table(X).rows(), 3)
    var floating: List[String] = ["floating"]
    var float32: List[String] = ["float32"]
    var selector = make_column_selector(dtype_include=floating.copy())
    assert_equal(len(selector(table).names), 3)
    assert_equal(len(make_column_selector(dtype_include=float32.copy())(table).names), 0)
    assert_equal(len(make_column_selector(dtype_exclude=floating.copy())(table).names), 0)
    with assert_raises():
        _ = make_column_selector(dtype_include=floating.copy(), dtype_exclude=floating.copy())(table)
    with assert_raises():
        _ = make_column_selector(pattern="a.*")(table)
    var selected = ColumnTransformer(ColumnEntry("a", "passthrough", selector.copy()))
    assert_equal(selected.fit_transform(table).shape[1], 3)
    var first: List[String] = ["age"]
    var named = ColumnTransformer(ColumnEntry("first", "passthrough", first.copy()), remainder="passthrough")
    var with_remainder = named.fit_transform_table(table)
    var remainder_names: List[String] = ["first__age", "remainder__income", "remainder__unused"]
    assert_equal(with_remainder.schema().names, remainder_names)
    assert_equal(named.transformers_()[1].columns.names[0], "income")
    with assert_raises():
        _ = named.transform(unseen)
    var schema = table.schema()
    assert_equal(len(ColumnKey.name_slice("age", "income").indices(schema)), 2)
    assert_equal(len(ColumnKey(Slice(None, None, None)).indices(schema)), 3)
    with assert_raises():
        _ = ColumnKey.name_slice("unused", "age", -1).indices(schema)
    with assert_raises():
        _ = ColumnKey.name_slice("age", "income", 0).indices(schema)
    var duplicates: List[String] = ["age", "age", "unused"]
    with assert_raises():
        _ = ColumnKey("age").indices(ColumnTable(X, duplicates).schema())
    with assert_raises():
        _ = ColumnTable(X, first)
    var f32 = zeros[DType.float32](Shape(2, 3))
    var t32 = ColumnTable(f32, names)
    var m32 = ColumnTransformer(ColumnEntry[NoTransformer[DType.float32], DType.float32]("all", "passthrough", make_column_selector(dtype_include=float32.copy())))
    var labeled32 = m32.fit_transform_table(t32)
    assert_equal(labeled32.values().shape[1], 3)
    assert_equal(labeled32.schema().dtypes[0], "float32")
    var wide = zeros[DType.float64](Shape(2))
    wide.unsafe_set(0, 1.0000000000000002)
    wide.unsafe_set(1, 3.5)
    var narrow = zeros[DType.float32](Shape(2))
    narrow.unsafe_set(0, 2.5)
    t32.add_numeric("wide", wide, position=0)
    t32.add_numeric("narrow", narrow, position=1)
    var all_numbers: List[String] = ["number"]
    var mixed32 = ColumnTransformer(ColumnEntry[NoTransformer[DType.float32], DType.float32](
        "all", "passthrough", make_column_selector(dtype_include=all_numbers^),
    ))
    var projected = mixed32.fit_transform(t32)
    assert_equal(projected.shape[1], 5)
    assert_equal(projected.unsafe_get(0), Float32(1.0))
    assert_equal(projected.unsafe_get(1), Float32(2.5))
    assert_equal(projected.unsafe_get(5), Float32(3.5))
    assert_equal(mixed32.get_feature_names_out()[0], "all__wide")
    with assert_raises(contains="cannot be borrowed"):
        _ = t32.values()
    var scalar32 = ColumnTransformer(ColumnEntry[NoTransformer[DType.float32], DType.float32](
        "scalar", "passthrough", "wide",
    ))
    with assert_raises(contains="should be 2D"):
        _ = scalar32.fit_transform(t32)
    var snapshot = table.copy()
    table.values().unsafe_set(0, 123)
    assert_equal(Float64(snapshot.values().unsafe_get(0)), 0.0)
    print("PASS: named numeric tables, dtype selectors and transform alignment")
