from std.testing import assert_equal, assert_raises, assert_true
from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSParams, PLSRegression, PLSSVD, PairedTableScores
from moxie.cross_decomposition._base import _TransformOutput
from moxie.cross_decomposition._contracts import Matrix, PairedScores
from moxie.cross_decomposition._pls import _CANONICAL, _CCA, _REGRESSION, _PLS
from numojo import NDArray, Shape, ones, zeros
from serialization import encode_values, inputs, same_array, same_scores, split_columns, targets

comptime F64 = DType.float64
comptime OutputTable = ColumnTable[F64]


def text_target[dtype: DType]() raises -> ColumnTable[dtype]:
    var table = ColumnTable(zeros[dtype](Shape(4, 0)), List[String]())
    table.add_strings("label", ["a", "b", "c", "d"])
    return table^


def mixed_target[dtype: DType](y: NDArray[dtype]) raises -> ColumnTable[dtype]:
    var rows = y.shape[0]
    var first = zeros[DType.int64](Shape(rows))
    var second = zeros[dtype](Shape(rows, 1))
    for row in range(rows):
        first.unsafe_set(row, Int64(y.item(row, 0)))
        second.unsafe_set(row, y.item(row, 1))
    var table = ColumnTable(second, ["alpha"])
    table.add_numeric("zeta", first, position=0)
    return table^


def emit(
    name: String, operation: String, x_scores: Matrix, y_scores: Matrix,
    x_rows: Int, y_rows: Int,
) raises:
    assert_equal(x_scores.shape, Shape(x_rows, 2))
    assert_equal(y_scores.shape, Shape(y_rows, 2))
    print(name + "|" + operation + "|" + encode_values(x_scores) + "|" + encode_values(y_scores))


def check_paired_table(
    scores: PairedTableScores, expected: PairedScores, components: List[String],
) raises:
    assert_equal(scores.x_scores.schema().names, components)
    assert_equal(scores.x_scores.schema().dtypes, ["float64", "float64"])
    same_array(scores.x_scores.values(), expected.x_scores)
    same_array(scores.y_scores, expected.y_scores)


def check_x_table(scores: OutputTable, expected: Matrix, components: List[String]) raises:
    assert_equal(scores.schema().names, components)
    assert_equal(scores.schema().dtypes, ["float64", "float64"])
    same_array(scores.values(), expected)


def check_x_output(
    scores: _TransformOutput, table_output: Bool, expected: Matrix, components: List[String],
) raises:
    if table_output:
        check_x_table(scores[OutputTable], expected, components)
    else:
        same_array(scores[Matrix], expected)


@no_inline
def check_pls[flavor: Int](var model: _PLS[flavor, F64]) raises:
    var x = inputs[F64]()
    var y = targets[F64](False)
    var x_table = ColumnTable(x, ["x0", "x1", "x2"])
    var y_table = ColumnTable(y, ["zeta", "alpha"])
    var query = mixed_target(targets[F64](False, rows=4))
    var original_query = query._numeric_input()
    var invalid = text_target[F64]()
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(x, invalid)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(x_table, invalid)
    var training = model.fit_transform(x_table, y_table)
    with assert_raises(contains="feature names"):
        _ = model.transform_output(ColumnTable(x, ["x1", "x0", "x2"]), invalid)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.transform(x, y_table), training)
    same_scores(model.fit(x, y_table).transform(x_table, y_table), training)
    assert_true(not model.feature_names_in_)
    same_scores(model.fit_transform(x, y_table), training)
    _ = model.fit(x_table, mixed_target(y))
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    var projection = model.transform(x_table, query)
    var components = model.get_feature_names_out()
    var mixed = mixed_target(y)
    var dtype_schema = mixed.schema().dtypes.copy()
    check_paired_table(model.fit_transform_table(x, mixed), training, components)
    assert_true(not model.feature_names_in_)
    check_paired_table(model.fit_transform_table(x_table, mixed), training, components)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.fit_transform_output(x, mixed)[PairedScores], training)
    same_scores(model.fit_transform_output(x_table, mixed)[PairedScores], training)
    _ = model.set_output(transform="table")
    check_paired_table(model.fit_transform_output(x, mixed)[PairedTableScores], training, components)
    var selected = model.fit_transform_output(x_table, mixed)
    ref selected_training = selected[PairedTableScores]
    check_paired_table(selected_training, training, components)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_array(x, inputs[F64]())
    same_array(x_table.values(), x)
    same_array(mixed._numeric_input(), y)
    assert_equal(mixed.schema().dtypes, dtype_schema)
    emit(
        model.name(), "fit_transform_output",
        selected_training.x_scores.values(), selected_training.y_scores, 6, 6,
    )
    _ = model.set_output(transform="default")
    check_paired_table(model.transform_table(x, query), projection, components)
    check_paired_table(model.transform_table(x_table, query), projection, components)
    same_scores(model.transform_output(x, query)[PairedScores], projection)
    same_scores(model.transform_output(x_table, query)[PairedScores], projection)
    _ = model.set_output(transform="table")
    check_paired_table(model.transform_output(x, query)[PairedTableScores], projection, components)
    check_paired_table(model.transform_output(x_table, query)[PairedTableScores], projection, components)
    var weights = ones[F64](Shape(6))
    weights.unsafe_set(0, 2.0)
    var score = model.score(x_table, y_table, weights.copy())
    assert_equal(model.score(x, y_table, weights.copy()), score)
    assert_equal(model.score(x, y, weights.copy()), score)
    same_array(x_table.values(), x)
    same_array(y_table.values(), y)
    same_array(query._numeric_input(), original_query)
    emit(model.name(), "fit_transform", training.x_scores, training.y_scores, 6, 6)
    emit(model.name(), "transform", projection.x_scores, projection.y_scores, 6, 4)
    print(model.name() + "|score|" + String(score))
    var bad = ColumnTable(zeros[F64](Shape(6, 0)), List[String]())
    bad.add_strings("label", ["a", "b", "c", "d", "e", "f"])
    with assert_raises(contains="TypeError"):
        _ = model.fit(x_table, bad)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.transform(x_table, query), projection)


@no_inline
def check_plssvd() raises:
    var model = PLSSVD(n_components=2)
    var x = inputs[F64]()
    var y = targets[F64](False)
    var x_table = ColumnTable(x, ["x0", "x1", "x2"])
    var y_table = ColumnTable(y, ["zeta", "alpha"])
    var query = mixed_target(targets[F64](False, rows=4))
    var invalid = text_target[F64]()
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(x, invalid)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(x_table, invalid)
    var training = model.fit_transform(x_table, y_table)
    with assert_raises(contains="feature names"):
        _ = model.transform_output(ColumnTable(x, ["x1", "x0", "x2"]), invalid)
    with assert_raises(contains="X has 1 features"):
        _ = model.transform(zeros[F64](Shape(6, 1)), invalid)
    with assert_raises(contains="TypeError"):
        _ = model.transform(x, invalid)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.transform(x, y_table), training)
    same_scores(model.fit(x, y_table).transform(x_table, y_table), training)
    assert_true(not model.feature_names_in_)
    same_scores(model.fit_transform(x, y_table), training)
    _ = model.fit(x_table, mixed_target(y))
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_array(x_table.values(), x)
    same_array(y_table.values(), y)
    emit(model.name(), "fit_transform", training.x_scores, training.y_scores, 6, 6)
    var projection = model.transform(x_table, query)
    var components = model.get_feature_names_out()
    var mixed = mixed_target(y)
    var dtype_schema = mixed.schema().dtypes.copy()
    check_paired_table(model.fit_transform_table(x, mixed), training, components)
    assert_true(not model.feature_names_in_)
    check_paired_table(model.fit_transform_table(x_table, mixed), training, components)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.fit_transform_output(x, mixed)[PairedScores], training)
    same_scores(model.fit_transform_output(x_table, mixed)[PairedScores], training)
    _ = model.set_output(transform="table")
    check_paired_table(model.fit_transform_output(x, mixed)[PairedTableScores], training, components)
    var selected = model.fit_transform_output(x_table, mixed)
    ref selected_training = selected[PairedTableScores]
    check_paired_table(selected_training, training, components)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_array(x, inputs[F64]())
    same_array(x_table.values(), x)
    same_array(mixed._numeric_input(), y)
    assert_equal(mixed.schema().dtypes, dtype_schema)
    emit(
        model.name(), "fit_transform_output",
        selected_training.x_scores.values(), selected_training.y_scores, 6, 6,
    )
    _ = model.set_output(transform="default")
    check_paired_table(model.transform_table(x, query), projection, components)
    check_paired_table(model.transform_table(x_table, query), projection, components)
    same_scores(model.transform_output(x, query)[PairedScores], projection)
    same_scores(model.transform_output(x_table, query)[PairedScores], projection)
    _ = model.set_output(transform="table")
    check_paired_table(model.transform_output(x, query)[PairedTableScores], projection, components)
    check_paired_table(model.transform_output(x_table, query)[PairedTableScores], projection, components)
    same_array(x_table.values(), x)
    same_array(query._numeric_input(), targets[F64](False, rows=4))
    emit(model.name(), "transform", projection.x_scores, projection.y_scores, 6, 4)


@no_inline
def check_mutable_inference[flavor: Int, dtype: DType]() raises:
    var params = PLSParams(2, True, "nipals", 500, 1e-6, True)
    var model = _PLS[flavor, dtype](params=params)
    var x = inputs[dtype]()
    var y = targets[dtype](False, rows=4)
    var feature_names: List[String] = ["x0", "x1", "x2"]
    var target_names: List[String] = ["zeta", "alpha"]
    var invalid = text_target[dtype]()
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_inplace(x, invalid)
    same_array(x, inputs[dtype]())
    _ = model.fit(ColumnTable(x, feature_names), targets[dtype](False))
    var expected = model.transform(x, y)
    var components = model.get_feature_names_out()
    for mixed in [False, True]:
        var dense_x = x.copy()
        var query = mixed_target(y) if mixed else ColumnTable(y, target_names)
        var schema = query.schema().dtypes.copy()
        var features = split_columns(x, feature_names) if mixed else ColumnTable(x, feature_names)
        var feature_dtypes = features.schema().dtypes.copy()
        for copy in [Optional(True), Optional[Bool]()]:
            same_scores(model.transform(dense_x, query, copy=copy), expected)
            same_scores(model.transform(features, query, copy=copy), expected)
            check_paired_table(model.transform_table(dense_x, query, copy=copy), expected, components)
            same_scores(model.transform_output(features, query, copy=copy)[PairedScores], expected)
            same_array(dense_x, x)
            same_array(features._numeric_input(), x)
            same_array(query._numeric_input(), y)

        var dense_scores = model.transform(dense_x, query, copy=False)
        same_scores(dense_scores, expected)
        var visible_y = query._numeric_input()
        assert_equal(query.schema().dtypes, schema)
        var layout = "mixed" if mixed else "matrix"
        print(
            model.name() + "|mutable_transform," + String(dtype) + "," + layout
            + "|" + encode_values(dense_scores.x_scores) + "|" + encode_values(dense_scores.y_scores)
            + "|" + encode_values(dense_x.astype[F64]()) + "|" + encode_values(visible_y.astype[F64]())
        )
        var labeled_query = mixed_target(y) if mixed else ColumnTable(y, target_names)
        check_paired_table(model.transform_table(features, labeled_query, copy=False), expected, components)
        same_array(labeled_query._numeric_input(), visible_y)
        same_array(features._numeric_input(), x if mixed else dense_x)
        assert_equal(features.schema().dtypes, feature_dtypes)

        _ = model.set_output(transform="table")
        var runtime_query = ColumnTable(y, target_names)
        var runtime_x = x.copy()
        check_paired_table(
            model.transform_output(runtime_x, runtime_query, copy=False)[PairedTableScores],
            expected, components,
        )
        same_array(runtime_x, dense_x)
        var runtime_features = ColumnTable(x, feature_names)
        runtime_query = ColumnTable(y, target_names)
        check_paired_table(
            model.transform_output(runtime_features, runtime_query, copy=False)[PairedTableScores],
            expected, components,
        )
        same_array(runtime_features.values(), dense_x)
        _ = model.set_output(transform="default")

    var renamed = ColumnTable(x, ["x1", "x0", "x2"])
    var query = ColumnTable(y, target_names)
    with assert_raises(contains="feature names"):
        _ = model.transform_inplace(renamed, query)
    same_array(renamed.values(), x)
    same_array(query.values(), y)

    with assert_raises(contains="feature names"):
        _ = model.transform_table(renamed, invalid, copy=False)
    same_array(renamed.values(), x)
    with assert_raises(contains="X has 1 features"):
        var narrow_x = zeros[dtype](Shape(6, 1))
        _ = model.transform_inplace(narrow_x, invalid)
    with assert_raises(contains="TypeError"):
        _ = model.transform(x, invalid, copy=True)
    same_array(x, inputs[dtype]())
    var features = ColumnTable(x, feature_names)
    with assert_raises(contains="TypeError"):
        _ = model.transform_output(features, invalid, copy=False)
    with assert_raises(contains="TypeError"):
        _ = model.transform_inplace(x, invalid)
    same_array(features.values(), x)
    assert_equal(invalid.schema().names, ["label"])
    assert_equal(invalid.rows(), 4)
    print(
        model.name() + "|invalid_target_after_x," + String(dtype)
        + "|" + encode_values(x.astype[F64]())
    )


def emit_inplace[dtype: DType](
    name: String, configured_copy: Bool, mixed: Bool,
    labeled: OutputTable, y_scores: Matrix, x: NDArray[dtype], y: ColumnTable[dtype],
) raises:
    var layout = "mixed" if mixed else "matrix"
    var operation = "inplace," + String(dtype) + "," + String(configured_copy) + "," + layout
    var visible_y = y._numeric_input()
    print(
        name + "|" + operation
        + "|" + ",".join(labeled.schema().names)
        + "|" + encode_values(labeled.values()) + "|" + encode_values(y_scores)
        + "|" + encode_values(x.astype[F64]()) + "|" + encode_values(visible_y.astype[F64]())
    )


@no_inline
def check_pls_inplace[flavor: Int, dtype: DType]() raises:
    var original_x = inputs[dtype]()
    var original_y = targets[dtype](False)
    var feature_names: List[String] = ["x0", "x1", "x2"]
    var target_names: List[String] = ["zeta", "alpha"]

    for configured_copy in [False, True]:
        var params = PLSParams(2, True, "nipals", 500, 1e-6, configured_copy)
        var model = _PLS[flavor, dtype](params=params)
        for mixed in [False, True]:
            var x = original_x.copy()
            var y = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            var paired = model.fit_transform_inplace(x, y)
            assert_true(not model.feature_names_in_)

            var x_table = ColumnTable(original_x, feature_names)
            var y_table = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            same_scores(model.fit_transform_inplace(x_table, y_table), paired)
            assert_equal(model.feature_names_in_.value(), feature_names)
            var components = model.get_feature_names_out()
            var fresh_x = original_x.copy()
            var fresh_y = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            var original_target = fresh_y.copy()
            var fresh_features = ColumnTable(original_x, feature_names)
            check_paired_table(model.fit_transform_table_inplace(fresh_x, fresh_y), paired, components)
            same_array(fresh_x, x)
            same_array(fresh_y._numeric_input(), y._numeric_input())
            fresh_y = original_target.copy()
            check_paired_table(model.fit_transform_table_inplace(fresh_features, fresh_y), paired, components)
            same_array(fresh_features.values(), x)
            same_array(fresh_y._numeric_input(), y._numeric_input())
            assert_equal(model.feature_names_in_.value(), feature_names)

            fresh_x = original_x.copy()
            fresh_y = original_target.copy()
            var labeled_array = model.fit_transform_x_table_inplace(fresh_x, fresh_y)
            check_x_table(labeled_array, paired.x_scores, components)
            assert_true(not model.feature_names_in_)
            same_array(fresh_x, x)
            same_array(fresh_y._numeric_input(), y._numeric_input())

            fresh_features = ColumnTable(original_x, feature_names)
            fresh_y = original_target.copy()
            var labeled = model.fit_transform_x_table_inplace(fresh_features, fresh_y)
            check_x_table(labeled, paired.x_scores, components)
            assert_equal(model.feature_names_in_.value(), feature_names)
            same_array(fresh_features.values(), x)
            same_array(fresh_y._numeric_input(), y._numeric_input())
            emit_inplace(
                model.name(), configured_copy, mixed, labeled, paired.y_scores,
                fresh_features.values(), fresh_y,
            )

            for table_output in [False, True]:
                _ = model.set_output(transform="table" if table_output else "default")
                fresh_x = original_x.copy()
                fresh_y = original_target.copy()
                var dense_result = model.fit_transform_output_inplace(fresh_x, fresh_y)
                if table_output:
                    check_paired_table(dense_result[PairedTableScores], paired, components)
                else:
                    same_scores(dense_result[PairedScores], paired)
                assert_true(not model.feature_names_in_)
                same_array(fresh_x, x)
                same_array(fresh_y._numeric_input(), y._numeric_input())

                fresh_features = ColumnTable(original_x, feature_names)
                fresh_y = original_target.copy()
                var named_result = model.fit_transform_output_inplace(fresh_features, fresh_y)
                if table_output:
                    check_paired_table(named_result[PairedTableScores], paired, components)
                else:
                    same_scores(named_result[PairedScores], paired)
                assert_equal(model.feature_names_in_.value(), feature_names)
                same_array(fresh_features.values(), x)
                same_array(fresh_y._numeric_input(), y._numeric_input())
                assert_equal(fresh_y.schema().dtypes, original_target.schema().dtypes)

                fresh_x = original_x.copy()
                fresh_y = original_target.copy()
                var x_result = model.fit_transform_x_output_inplace(fresh_x, fresh_y)
                check_x_output(x_result, table_output, paired.x_scores, components)
                assert_true(not model.feature_names_in_)
                same_array(fresh_x, x)
                same_array(fresh_y._numeric_input(), y._numeric_input())

                fresh_features = ColumnTable(original_x, feature_names)
                fresh_y = original_target.copy()
                var named_x_result = model.fit_transform_x_output_inplace(fresh_features, fresh_y)
                check_x_output(named_x_result, table_output, paired.x_scores, components)
                assert_equal(model.feature_names_in_.value(), feature_names)
                same_array(fresh_features.values(), x)
                same_array(fresh_y._numeric_input(), y._numeric_input())
                assert_equal(fresh_y.schema().dtypes, original_target.schema().dtypes)
            same_array(x_table.values(), x)
            same_array(y_table._numeric_input(), y._numeric_input())

            x = original_x.copy()
            y = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            same_scores(model.fit_inplace(x, y).transform(x, y), paired)

            x_table = ColumnTable(original_x, feature_names)
            y_table = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            same_scores(model.fit_inplace(x_table, y_table).transform(x_table, y_table), paired)
            assert_equal(model.feature_names_in_.value(), feature_names)

            x = original_x.copy()
            y = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            same_array(model.fit_transform_x_inplace(x, y), paired.x_scores)

            x_table = ColumnTable(original_x, feature_names)
            y_table = mixed_target(original_y) if mixed else ColumnTable(original_y, target_names)
            same_array(model.fit_transform_x_inplace(x_table, y_table), paired.x_scores)


@no_inline
def check_plssvd_inplace[dtype: DType]() raises:
    var original_x = inputs[dtype]()
    var original_y = targets[dtype](False)
    var names: List[String] = ["x0", "x1", "x2"]
    for configured_copy in [False, True]:
        var model = PLSSVD[dtype](n_components=2, copy=configured_copy)
        for mixed in [False, True]:
            var x = original_x.copy()
            var y = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            var paired = model.fit_transform_inplace(x, y)
            var x_table = ColumnTable(original_x, names)
            var y_table = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            same_scores(model.fit_transform_inplace(x_table, y_table), paired)
            assert_equal(model.feature_names_in_.value(), names)
            var components = model.get_feature_names_out()
            var fresh_x = original_x.copy()
            var fresh_y = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            var original_target = fresh_y.copy()
            var fresh_features = ColumnTable(original_x, names)
            check_paired_table(model.fit_transform_table_inplace(fresh_x, fresh_y), paired, components)
            same_array(fresh_x, x)
            same_array(fresh_y._numeric_input(), y._numeric_input())
            fresh_y = original_target.copy()
            check_paired_table(model.fit_transform_table_inplace(fresh_features, fresh_y), paired, components)
            same_array(fresh_features.values(), x)
            same_array(fresh_y._numeric_input(), y._numeric_input())
            assert_equal(model.feature_names_in_.value(), names)

            fresh_x = original_x.copy()
            fresh_y = original_target.copy()
            var labeled_array = model.fit_transform_x_table_inplace(fresh_x, fresh_y)
            check_x_table(labeled_array, paired.x_scores, components)
            assert_true(not model.feature_names_in_)
            same_array(fresh_x, x)
            same_array(fresh_y._numeric_input(), y._numeric_input())

            fresh_features = ColumnTable(original_x, names)
            fresh_y = original_target.copy()
            var labeled = model.fit_transform_x_table_inplace(fresh_features, fresh_y)
            check_x_table(labeled, paired.x_scores, components)
            assert_equal(model.feature_names_in_.value(), names)
            same_array(fresh_features.values(), x)
            same_array(fresh_y._numeric_input(), y._numeric_input())
            emit_inplace(
                model.name(), configured_copy, mixed, labeled, paired.y_scores,
                fresh_features.values(), fresh_y,
            )

            for table_output in [False, True]:
                _ = model.set_output(transform="table" if table_output else "default")
                fresh_x = original_x.copy()
                fresh_y = original_target.copy()
                var dense_result = model.fit_transform_output_inplace(fresh_x, fresh_y)
                if table_output:
                    check_paired_table(dense_result[PairedTableScores], paired, components)
                else:
                    same_scores(dense_result[PairedScores], paired)
                assert_true(not model.feature_names_in_)
                same_array(fresh_x, x)
                same_array(fresh_y._numeric_input(), y._numeric_input())

                fresh_features = ColumnTable(original_x, names)
                fresh_y = original_target.copy()
                var named_result = model.fit_transform_output_inplace(fresh_features, fresh_y)
                if table_output:
                    check_paired_table(named_result[PairedTableScores], paired, components)
                else:
                    same_scores(named_result[PairedScores], paired)
                assert_equal(model.feature_names_in_.value(), names)
                same_array(fresh_features.values(), x)
                same_array(fresh_y._numeric_input(), y._numeric_input())
                assert_equal(fresh_y.schema().dtypes, original_target.schema().dtypes)

                fresh_x = original_x.copy()
                fresh_y = original_target.copy()
                var x_result = model.fit_transform_x_output_inplace(fresh_x, fresh_y)
                check_x_output(x_result, table_output, paired.x_scores, components)
                assert_true(not model.feature_names_in_)
                same_array(fresh_x, x)
                same_array(fresh_y._numeric_input(), y._numeric_input())

                fresh_features = ColumnTable(original_x, names)
                fresh_y = original_target.copy()
                var named_x_result = model.fit_transform_x_output_inplace(fresh_features, fresh_y)
                check_x_output(named_x_result, table_output, paired.x_scores, components)
                assert_equal(model.feature_names_in_.value(), names)
                same_array(fresh_features.values(), x)
                same_array(fresh_y._numeric_input(), y._numeric_input())
                assert_equal(fresh_y.schema().dtypes, original_target.schema().dtypes)
            same_array(x_table.values(), x)
            same_array(y_table._numeric_input(), y._numeric_input())

            x = original_x.copy()
            y = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            same_scores(model.fit_inplace(x, y).transform(x, y), paired)
            assert_true(not model.feature_names_in_)

            x_table = ColumnTable(original_x, names)
            y_table = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            same_scores(model.fit_inplace(x_table, y_table).transform(x_table, y_table), paired)

            x = original_x.copy()
            y = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            same_array(model.fit_transform_x_inplace(x, y), paired.x_scores)

            x_table = ColumnTable(original_x, names)
            y_table = mixed_target(original_y) if mixed else ColumnTable(original_y, ["zeta", "alpha"])
            same_array(model.fit_transform_x_inplace(x_table, y_table), paired.x_scores)


@no_inline
def check_pls_x_only[flavor: Int, dtype: DType]() raises:
    var model = _PLS[flavor, dtype](params=PLSParams(2, True, "nipals", 500, 1e-6, True))
    var x = inputs[dtype]()
    var original_y = targets[dtype](False)
    var names: List[String] = ["x0", "x1", "x2"]
    var features = split_columns(x, names)
    var y = mixed_target(original_y)
    var target_schema = y.schema()

    for configured_copy in [False, True]:
        _ = model.set_params(copy=configured_copy)
        _ = model.set_output(transform="default")
        var dense = model.fit_transform_x(x, y)
        assert_equal(dense.shape, Shape(6, 2))
        assert_true(not model.feature_names_in_)
        same_array(model.fit_transform_x(features, y), dense)
        assert_equal(model.feature_names_in_.value(), names)

        var labeled = model.fit_transform_x_table(x, y)
        var components = labeled.schema().names.copy()
        assert_equal(labeled.schema().dtypes, ["float64", "float64"])
        same_array(labeled.values(), dense)
        var named_labeled = model.fit_transform_x_table(features, y)
        assert_equal(named_labeled.schema().names, components)
        same_array(named_labeled.values(), dense)

        var runtime = model.fit_transform_x_output(x, y)
        assert_true(runtime.isa[Matrix]())
        same_array(runtime[Matrix], dense)
        _ = model.set_output(transform="table")
        var selected = model.fit_transform_x_output(features, y)
        assert_true(selected.isa[OutputTable]())
        assert_equal(selected[OutputTable].schema().names, components)
        same_array(selected[OutputTable].values(), dense)
        assert_equal(model.feature_names_in_.value(), names)

        var bad = ColumnTable(zeros[dtype](Shape(6, 0)), List[String]())
        bad.add_strings("label", ["a", "b", "c", "d", "e", "f"])
        with assert_raises(contains="TypeError"):
            _ = model.fit_transform_x_output(x, bad)
        assert_equal(model.feature_names_in_.value(), names)
        same_array(model.transform(features), dense)

        same_array(x, inputs[dtype]())
        same_array(features._numeric_input(), x)
        same_array(y._numeric_input(), original_y)
        assert_equal(y.schema().names, target_schema.names)
        assert_equal(y.schema().dtypes, target_schema.dtypes)
        print(
            model.name() + "|x_only," + String(dtype) + "," + String(configured_copy)
            + "|" + ",".join(components) + "|" + encode_values(dense)
        )


@no_inline
def check_plssvd_x_only[dtype: DType]() raises:
    var x = inputs[dtype]()
    var original_y = targets[dtype](False)
    var names: List[String] = ["x0", "x1", "x2"]
    var features = ColumnTable(x, names)
    var y = ColumnTable(original_y, ["zeta", "alpha"])
    for configured_copy in [False, True]:
        var model = PLSSVD[dtype](n_components=2, copy=configured_copy)
        var dense = model.fit_transform_x(x, y)
        assert_equal(dense.shape, Shape(6, 2))
        same_array(model.fit_transform_x(features, y), dense)
        assert_equal(model.feature_names_in_.value(), names)

        var labeled = model.fit_transform_x_table(features, y)
        var components = labeled.schema().names.copy()
        assert_equal(labeled.schema().dtypes, ["float64", "float64"])
        same_array(labeled.values(), dense)
        same_array(model.fit_transform_x_table(x, y).values(), dense)
        assert_true(not model.feature_names_in_)

        var runtime = model.fit_transform_x_output(features, y)
        assert_true(runtime.isa[Matrix]())
        same_array(runtime[Matrix], dense)
        _ = model.set_output(transform="table")
        var selected = model.fit_transform_x_output(x, y)
        assert_true(selected.isa[OutputTable]())
        assert_equal(selected[OutputTable].schema().names, components)
        same_array(selected[OutputTable].values(), dense)

        same_array(x, inputs[dtype]())
        same_array(features.values(), x)
        same_array(y.values(), original_y)
        print(
            model.name() + "|x_only," + String(dtype) + "," + String(configured_copy)
            + "|" + ",".join(components) + "|" + encode_values(dense)
        )


@no_inline
def check_named_fit_validation[flavor: Int]() raises:
    var model = _PLS[flavor, F64](params=PLSParams(2, True, "nipals", 500, 1e-6, False))
    var x = inputs[F64]()
    var names: List[String] = ["x0", "x1", "x2"]
    var features = ColumnTable(x, names)
    var target = ColumnTable(targets[F64](False), ["zeta", "alpha"])
    var expected = model.fit_transform(features, target)
    var short_text = text_target[F64]()
    var text = ColumnTable(zeros[F64](Shape(6, 0)), List[String]())
    text.add_strings("label", ["a", "b", "c", "d", "e", "f"])

    _ = model.set_params(n_components=0)
    with assert_raises(contains="InvalidParameterError"):
        _ = model.fit(x, short_text)
    with assert_raises(contains="InvalidParameterError"):
        _ = model.fit_inplace(features, short_text)
    _ = model.set_params(n_components=2)

    with assert_raises(contains="inconsistent numbers of samples: [6, 4]"):
        _ = model.fit_transform(features, short_text)
    with assert_raises(contains="inconsistent numbers of samples: [6, 4]"):
        _ = model.fit_transform_inplace(x, short_text)

    var nonfinite = x.copy()
    nonfinite.unsafe_set(0, Float64("nan"))
    var nonfinite_table = ColumnTable(nonfinite, names)
    with assert_raises(contains="Input X contains NaN"):
        _ = model.fit_transform_table(nonfinite, text)
    with assert_raises(contains="Input X contains NaN"):
        _ = model.fit_transform_x_output(nonfinite_table, text)
    with assert_raises(contains="Input X contains NaN"):
        _ = model.fit_transform_output_inplace(nonfinite_table, text)

    with assert_raises(contains="TypeError"):
        _ = model.fit_inplace(features, text)
    assert_equal(text.string_column(0), ["a", "b", "c", "d", "e", "f"])
    assert_equal(model.feature_names_in_.value(), names)
    same_array(x, inputs[F64]())
    same_array(features.values(), x)
    same_scores(model.transform(features, target), expected)
    print(model.name() + "|named_fit_validation")


@no_inline
def check_plssvd_named_fit_validation() raises:
    var model = PLSSVD(n_components=2, copy=False)
    var x = inputs[F64]()
    var names: List[String] = ["x0", "x1", "x2"]
    var features = ColumnTable(x, names)
    var target = ColumnTable(targets[F64](False), ["zeta", "alpha"])
    var expected = model.fit_transform(features, target)
    var short_text = text_target[F64]()
    var text = ColumnTable(zeros[F64](Shape(6, 0)), List[String]())
    text.add_strings("label", ["a", "b", "c", "d", "e", "f"])

    _ = model.set_params(n_components=0)
    with assert_raises(contains="InvalidParameterError"):
        _ = model.fit_inplace(features, short_text)
    _ = model.set_params(n_components=2)
    with assert_raises(contains="inconsistent numbers of samples: [6, 4]"):
        _ = model.fit_transform(features, short_text)

    var nonfinite = x.copy()
    nonfinite.unsafe_set(0, Float64("nan"))
    with assert_raises(contains="Input X contains NaN"):
        _ = model.fit_transform_x_output(ColumnTable(nonfinite, names), text)

    with assert_raises(contains="TypeError"):
        _ = model.fit_inplace(features, text)
    assert_equal(model.feature_names_in_.value(), names)
    same_array(features.values(), x)
    same_scores(model.transform(features, target), expected)
    print(model.name() + "|named_fit_validation")


def main() raises:
    check_named_fit_validation[_REGRESSION]()
    check_named_fit_validation[_CANONICAL]()
    check_named_fit_validation[_CCA]()
    check_plssvd_named_fit_validation()
    check_pls(PLSRegression(n_components=2, copy=False))
    check_pls(PLSCanonical(n_components=2, algorithm="svd", copy=False))
    check_pls(CCA(n_components=2, copy=False))
    check_plssvd()
    check_mutable_inference[_REGRESSION, F64]()
    check_mutable_inference[_CANONICAL, F64]()
    check_mutable_inference[_CCA, F64]()
    check_mutable_inference[_REGRESSION, DType.float32]()
    check_pls_inplace[_REGRESSION, F64]()
    check_pls_inplace[_CANONICAL, F64]()
    check_pls_inplace[_CCA, F64]()
    check_plssvd_inplace[F64]()
    check_pls_inplace[_REGRESSION, DType.float32]()
    check_plssvd_inplace[DType.float32]()
    check_pls_x_only[_REGRESSION, F64]()
    check_pls_x_only[_CANONICAL, F64]()
    check_pls_x_only[_CCA, F64]()
    check_plssvd_x_only[F64]()
    check_pls_x_only[_REGRESSION, DType.float32]()
    check_plssvd_x_only[DType.float32]()
    var model = PLSRegression[DType.float32](n_components=1)
    var x = inputs[DType.float32]()
    var y = targets[DType.float32](True).reshape(Shape(6, 1))
    _ = model.fit(x, ColumnTable(y, ["single"]))
    var prediction = model.predict(x)
    assert_equal(prediction.shape, Shape(6, 1))
    print(model.name() + "|single_target|" + encode_values(prediction))
