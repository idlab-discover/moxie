from std.testing import assert_equal, assert_raises, assert_true
from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression, PLSSVD
from moxie.cross_decomposition._base import _TransformOutput
from moxie.cross_decomposition._contracts import Matrix
from moxie.cross_decomposition._pls import _PLS
from serialization import encode_values, inputs, same_array, split_columns, targets

comptime OutputTable = ColumnTable[DType.float64]


def check_output(
    model_name: String, dense: _TransformOutput, labeled: _TransformOutput,
    matrix_backed: OutputTable, mixed_columns: OutputTable,
    components: List[String],
) raises:
    assert_true(dense.isa[Matrix]())
    assert_true(labeled.isa[OutputTable]())
    ref table = labeled[OutputTable]
    assert_equal(table.schema().names, components)
    same_array(table.values(), dense[Matrix])
    assert_equal(matrix_backed.schema().names, components)
    assert_equal(mixed_columns.schema().names, components)
    same_array(matrix_backed.values(), table.values())
    same_array(mixed_columns.values(), table.values())
    print(model_name + "|" + ",".join(components) + "|" + encode_values(mixed_columns.values()))


@no_inline
def check_pls[flavor: Int, dtype: DType](var model: _PLS[flavor, dtype], single: Bool) raises:
    var x = inputs[dtype]()
    var y = targets[dtype](single)
    var names: List[String] = ["mass", "âge", "taux"]
    var table = ColumnTable(x, names)
    var mixed = split_columns(x, names)
    with assert_raises(contains="requires y"):
        _ = model.fit_transform_output(mixed)
    with assert_raises(contains="fit_transform_table requires y"):
        _ = model.fit_transform_table(mixed)
    assert_true(not model.__sklearn_is_fitted__())
    var static_matrix = model.fit_transform_table(table, Optional(y.copy()))
    assert_equal(model.feature_names_in_.value(), names)
    var dense = model.fit_transform_output(table, Optional(y.copy()))
    _ = model.set_output(transform="table")
    var labeled = model.fit_transform_output(mixed, Optional(y.copy()))
    var static_mixed = model.fit_transform_table(mixed, Optional(y.copy()))
    assert_equal(model.feature_names_in_.value(), names)
    check_output(
        model.name(), dense, labeled, static_matrix, static_mixed, model.get_feature_names_out(),
    )
    var paired = model.fit_transform_table(mixed, y)
    same_array(paired.x_scores.values(), static_mixed.values())
    same_array(paired.y_scores, model.transform(mixed, y).y_scores)
    same_array(labeled[OutputTable].values(), model.transform(mixed))
    same_array(table.values(), x)
    same_array(mixed._numeric_input(), x)


def check_plssvd() raises:
    var model = PLSSVD[DType.float32](2)
    var x = inputs[DType.float32]()
    var y = targets[DType.float32](False)
    var names: List[String] = ["mass", "âge", "taux"]
    var table = ColumnTable(x, names)
    var mixed = split_columns(x, names)
    with assert_raises(contains="requires y"):
        _ = model.fit_transform_output(mixed)
    with assert_raises(contains="fit_transform_table requires y"):
        _ = model.fit_transform_table(mixed)
    assert_true(not model.__sklearn_is_fitted__())
    var static_matrix = model.fit_transform_table(table, Optional(y.copy()))
    assert_equal(model.feature_names_in_.value(), names)
    var dense = model.fit_transform_output(table, Optional(y.copy()))
    _ = model.set_output(transform="table")
    var labeled = model.fit_transform_output(mixed, Optional(y.copy()))
    var static_mixed = model.fit_transform_table(mixed, Optional(y.copy()))
    assert_equal(model.feature_names_in_.value(), names)
    check_output(
        model.name(), dense, labeled, static_matrix, static_mixed, model.get_feature_names_out(),
    )
    var paired = model.fit_transform_table(mixed, y)
    same_array(paired.x_scores.values(), static_mixed.values())
    same_array(paired.y_scores, model.transform(mixed, y).y_scores)
    same_array(labeled[OutputTable].values(), model.transform(mixed))
    same_array(table.values(), x)
    same_array(mixed._numeric_input(), x)


def main() raises:
    check_pls(PLSRegression[DType.float32](2), True)
    check_pls(PLSCanonical(2, algorithm="svd"), False)
    check_pls(CCA(2, copy=False), False)
    check_plssvd()
