import numojo as nm
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises
from moxie import clone
from moxie.utils._categorical import CategoricalColumn, NumericCategories
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer
from moxie.impute import CategoricalNumericImputer, MissingIndicator
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OrdinalEncoder
from moxie.preprocessing._vocabulary import NumericKind


def vector[dtype: DType](values: List[Scalar[dtype]]) raises -> nm.NDArray[dtype]:
    var result = nm.zeros[dtype](nm.Shape(len(values)))
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def emit[dtype: DType](X: List[CategoricalColumn[NumericCategories[dtype]]], rows: Int) raises:
    print(rows, len(X))
    for i in range(rows):
        for column in X:
            comptime if dtype == DType.bool:
                print(Int(column.get(i).value()))
            else:
                print(column.get(i).value())


def emit_table[dtype: DType, table_dtype: DType](X: ColumnTable[table_dtype]) raises:
    var schema = X.schema()
    var indices = List[Int](capacity=len(schema.names))
    print(len(schema.names))
    for index in range(len(schema.names)):
        print(schema.names[index])
        indices.append(index)
    emit[dtype](X.categorical_columns[NumericCategories[dtype]](indices), X.rows())


def compare[dtype: DType](lo: Scalar[dtype], hi: Scalar[dtype], extra: Scalar[dtype]) raises:
    comptime Model = CategoricalNumericImputer[dtype]
    var train = ColumnTable(nm.zeros[DType.float64](nm.Shape(4, 1)), ["measurement"])
    var values = NumericCategories[dtype](vector[dtype]([lo, hi, extra]))
    train.add_categorical("count", Model.Column(values, vector[DType.int64]([1, -1, 0, -1])))
    train.add_categorical("empty", Model.Column(values, vector[DType.int64]([-1, -1, -1, -1])))
    train.add_categorical("complete", Model.Column(values, vector[DType.int64]([1, 1, 0, 1])))
    var query = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 1)), ["measurement"])
    var other = NumericCategories[dtype](vector[dtype]([hi, extra]))
    query.add_categorical("complete", Model.Column(other, vector[DType.int64]([1, -1])))
    query.add_categorical("count", Model.Column(other, vector[DType.int64]([0, -1])))
    query.add_categorical("empty", Model.Column(other, vector[DType.int64]([0, -1])))
    var X = train.categorical_columns[Model.Domain]([1, 2, 3])
    var Z = query.categorical_columns[Model.Domain]([2, 3, 1])
    var names: List[String] = ["count", "empty", "complete"]
    var named_train = ColumnTable(nm.zeros[DType.float32](nm.Shape(4, 0)), [])
    var named_query = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 0)), [])
    var reordered = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 0)), [])
    var wrong_kind = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 0)), [])
    for index in range(len(names)):
        named_train.add_categorical(names[index], X[index])
        named_query.add_categorical(names[index], Z[index])
    for index in [2, 0, 1]:
        reordered.add_categorical(names[index], Z[index])
    wrong_kind.add_strings("count", ["one", "two"])
    wrong_kind.add_categorical("empty", Z[1])
    wrong_kind.add_categorical("complete", Z[2])

    for strategy in ["most_frequent", "constant"]:
        for keep in [False, True]:
            var model = Model(strategy=strategy, fill_value=extra, keep_empty_features=keep)
            var fresh = clone(model)
            with assert_raises(contains="NotFittedError"):
                _ = fresh.transform(Z)
            var fitted = model.fit_transform(X)
            assert_equal(fitted[0].domain().size(), 3)
            for statistic in model.statistics_:
                if statistic:
                    print(statistic.value())
                else:
                    print("missing")
            var out_names = model.get_feature_names_out(names.copy())
            print(len(out_names))
            for name in out_names:
                print(name)
            emit[dtype](fitted, 4)
            var replay = model.transform(Z)
            emit[dtype](replay, 2)

            var named = clone(model)
            with assert_raises(contains="NotFittedError"):
                _ = named.transform_table(named_query)
            var labeled: ColumnTable[DType.float32] = named.fit_transform_table(named_train)
            emit_table[dtype](labeled)
            var labeled_query: ColumnTable[DType.float64] = named.transform_table(named_query)
            emit_table[dtype](labeled_query)
            assert_equal(named.feature_names_in_.value(), names)
            assert_equal(named.get_feature_names_out(), out_names)
            assert_equal(len(model.fit_warnings), Int(not keep))
            assert_equal(len(named.fit_warnings), Int(not keep))
            if not keep:
                assert_equal(model.fit_warnings[0].category, "UserWarning")
                assert_equal(named.fit_warnings[0].category, "UserWarning")
                print(model.fit_warnings[0].message)
                print(named.fit_warnings[0].message)
            assert_equal(named.transform(named_query)[0].domain().size(), replay[0].domain().size())
            with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
                _ = named.transform(reordered)
            with assert_raises(contains="ValueError: input_features is not equal to feature_names_in_"):
                _ = named.get_feature_names_out(reordered.schema().names.copy())
            with assert_raises(contains="TypeError"):
                _ = named.fit(wrong_kind)
            assert_equal(named.feature_names_in_.value(), names)
            assert_equal(len(named.fit_warnings), Int(not keep))
            var fresh_named = clone(named)
            assert_false(Bool(fresh_named.feature_names_in_))
            assert_equal(len(fresh_named.fit_warnings), 0)
            _ = named.fit(named_query)
            assert_equal(len(named.fit_warnings), 0)
            _ = named.fit(X)
            assert_false(Bool(named.feature_names_in_))

            assert_equal(replay[0].domain().size(), 3 if strategy == "most_frequent" else 2)
            assert_false(Bool(X[0].get(1)))
            assert_false(Bool(Z[0].get(1)))
            assert_false(clone(model).__sklearn_is_fitted__())
            with assert_raises(contains="features, but SimpleImputer is expecting"):
                _ = model.transform([Z[0].copy()])
            with assert_raises(contains="matching rows"):
                _ = model.fit([X[0].copy(), Z[1].copy(), X[2].copy()])
            assert_equal(model.transform(Z)[0].get(1).value(), replay[0].get(1).value())
            var snapshot = model.copy()
            _ = model.fit(Z)
            if strategy == "most_frequent":
                assert_equal(model.transform(Z)[0].get(1).value(), hi)
            assert_equal(snapshot.transform(Z)[0].get(1).value(), replay[0].get(1).value())
            _ = model.set_params(strategy="constant", keep_empty_features=True)
            assert_false(model.__sklearn_is_fitted__())
            assert_equal(len(model.fit_warnings), 0)
            assert_equal(model.fit_transform(X)[1].get(1).value(), extra)
            _ = model.set_params(fill_value=None)
            assert_equal(model.fit_transform(X)[1].get(1).value(), Scalar[dtype](0))

    var invalid = Model(strategy="mean")
    with assert_raises(contains="most_frequent or constant"):
        _ = invalid.fit(X)
    var empty = Model()
    assert_equal(len(empty.fit_transform([X[1].copy()])), 0)
    var all_missing = ColumnTable(nm.zeros[DType.float64](nm.Shape(4, 0)), [])
    all_missing.add_categorical("empty", X[1])
    var dropped = empty.fit_transform_table(all_missing)
    assert_equal(dropped.rows(), 4)
    assert_equal(len(dropped.schema().names), 0)
    with assert_raises(contains="ValueError: Found array with 0 sample(s) (shape=(0, 0)) while a minimum of 1 is required by SimpleImputer."):
        _ = empty.fit([])


def check_boolean() raises:
    comptime Model = CategoricalNumericImputer[DType.bool]
    var domain = Model.Domain(vector[DType.bool]([False, True]))
    var column = Model.Column(domain, vector[DType.int64]([0, 1, -1]))
    var absent = Model.Column(domain, vector[DType.int64]([-1, -1, -1]))
    var model = Model(keep_empty_features=True)
    var X: Model.Input = [column^, absent^]
    var result = model.fit_transform(X)
    var named = ColumnTable(nm.zeros[DType.float64](nm.Shape(3, 0)), [])
    named.add_categorical("flag", X[0])
    var wrong = ColumnTable(nm.zeros[DType.float64](nm.Shape(3, 0)), [])
    var numeric = NumericCategories[DType.int64](vector[DType.int64]([0, 1]))
    wrong.add_categorical("flag", CategoricalColumn(numeric, vector[DType.int64]([0, 1, -1])))
    _ = model.fit(named)
    with assert_raises(contains="different categorical domain"):
        _ = model.transform(wrong)
    assert_equal(model.transform_table(named).categorical_columns[Model.Domain]([0])[0].get(2).value(), False)
    assert_equal(result[0].get(2).value(), False)
    assert_equal(result[1].get(2).value(), False)
    _ = model.set_params(strategy="constant", fill_value=Scalar[DType.bool](True))
    var constant = model.fit_transform(X)
    assert_equal(constant[0].get(0).value(), False)
    assert_equal(constant[0].get(2).value(), True)
    assert_equal(constant[1].get(2).value(), True)
    for output in [result^, constant^]:
        print(3, len(output))
        for i in range(3):
            for column in output:
                print(Int(column.get(i).value()))


def check_raw[dtype: DType](lo: Scalar[dtype], hi: Scalar[dtype]) raises:
    comptime Model = CategoricalNumericImputer[dtype]
    var train = ColumnTable(nm.zeros[DType.float32](nm.Shape(3, 0)), [])
    var query = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 0)), [])
    var raw = vector[dtype]([hi, lo, hi])
    comptime if dtype == DType.float32 or dtype == DType.float64:
        raw.unsafe_set(1, nan[dtype]())
    comptime if dtype == DType.float32:
        train = ColumnTable(rebind[nm.NDArray[DType.float32]](raw.reshape(nm.Shape(3, 1))), ["raw"])
    else:
        train.add_numeric("raw", raw)
    var query_raw = vector[dtype]([lo, hi])
    comptime if dtype == DType.float32 or dtype == DType.float64:
        query_raw.unsafe_set(1, nan[dtype]())
    query.add_numeric("raw", query_raw)
    var domain = Model.Domain(vector[dtype]([lo, hi]))
    train.add_categorical("tagged", Model.Column(domain, vector[DType.int64]([1, -1, 0])))
    var query_tagged = Model.Column(domain, vector[DType.int64]([-1, 1]))
    query.add_categorical("tagged", query_tagged)

    var wrong_dtype = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 0)), [])
    comptime if dtype == DType.float64:
        wrong_dtype.add_numeric("raw", vector[DType.float32]([0.0, 1.0]))
    else:
        wrong_dtype.add_numeric("raw", vector[DType.float64]([0.0, 1.0]))
    wrong_dtype.add_categorical("tagged", query_tagged)
    for strategy in ["most_frequent", "constant"]:
        var model = Model(strategy=strategy, fill_value=lo)
        emit_table[dtype](model.fit_transform_table(train))
        with assert_raises(contains="TypeError"):
            _ = model.transform(wrong_dtype)
        emit_table[dtype](model.transform_table(query))
        assert_equal(model.feature_names_in_.value(), ["raw", "tagged"])


def check_composition() raises:
    comptime Model = CategoricalNumericImputer[DType.int64]
    var domain = Model.Domain(vector[DType.int64]([9007199254740992, 9007199254740993]))
    var X = ColumnTable(nm.zeros[DType.float64](nm.Shape(3, 1)), ["measurement"])
    X.add_categorical("count", Model.Column(domain, vector[DType.int64]([1, -1, 0])), position=0)
    var Z = ColumnTable(nm.zeros[DType.float64](nm.Shape(2, 1)), ["measurement"])
    Z.add_categorical("count", Model.Column(domain, vector[DType.int64]([-1, 1])))
    var stage = make_pipeline(Model(), OrdinalEncoder[NumericKind[DType.int64]]())
    assert_equal(stage.transformer_name, "simpleimputer")
    var names: List[String] = ["count"]
    var model = ColumnTransformer(ColumnEntry("category", stage^, names^))
    var fitted = model.fit_transform(X)
    var held_out = model.transform(Z)
    print(fitted.shape[0], fitted.shape[1])
    for i in range(fitted.size):
        print(fitted.unsafe_get(i))
    print(held_out.shape[0], held_out.shape[1])
    for i in range(held_out.size):
        print(held_out.unsafe_get(i))
    for name in model.get_feature_names_out():
        print(name)
    var indicator = MissingIndicator()
    var missing = indicator.fit_transform(X.categorical_columns[Model.Domain]([0]))
    assert_equal(missing.shape[1], 1)
    assert_equal(missing.unsafe_get(1), True)


def main() raises:
    compare[DType.int64](9007199254740992, 9007199254740993, 9007199254740994)
    compare[DType.float32](-1.5, 0.5, 9.25)
    compare[DType.float64](-1.5, 0.5, 9.25)
    check_boolean()
    check_raw[DType.int64](9007199254740992, 9007199254740993)
    check_raw[DType.float32](-1.5, 0.5)
    check_raw[DType.float64](-1.5, 0.5)
    check_raw[DType.bool](False, True)
    var invalid_fill = CategoricalNumericImputer[DType.float64](
        strategy="constant", fill_value=Float64("nan"),
    )
    with assert_raises(contains="must be finite"):
        _ = invalid_fill.fit([])
    check_composition()
