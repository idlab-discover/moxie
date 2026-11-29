from std.testing import assert_equal, assert_true
from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression, PLSSVD
from moxie.cross_decomposition._contracts import Matrix
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray
from serialization import encode_values, inputs, same_array, split_columns, targets


comptime OutputTable = ColumnTable[DType.float64]


def emit[dtype: DType](
    model: String, configured_copy: Bool, layout: String, components: List[String],
    training: Matrix, x: NDArray[dtype], y: NDArray[dtype],
) raises:
    print(
        model + "|" + String(dtype) + "|" + String(configured_copy) + "|" + layout
        + "|" + ",".join(components) + "|" + encode_values(training)
        + "|" + encode_values(x.astype[DType.float64]()) + "|" + encode_values(y.astype[DType.float64]())
    )


def check_pls[flavor: Int, dtype: DType](var model: _PLS[flavor, dtype], single: Bool) raises:
    var original_x = inputs[dtype]()
    var original_y = targets[dtype](single)
    var names: List[String] = ["mass", "âge", "taux"]
    for configured_copy in [True, False]:
        _ = model.set_params(copy=configured_copy)
        _ = model.set_output(transform="default")
        var x = original_x.copy()
        var y = original_y.copy()
        var dense = model.fit_transform_x_inplace(x, y)
        var components = model.get_feature_names_out()
        assert_true(not model.feature_names_in_)
        emit(model.name(), configured_copy, "array", components, dense, x, y)

        var paired_x = original_x.copy()
        var paired_y = original_y.copy()
        var paired = model.fit_transform_inplace(paired_x, paired_y)
        same_array(dense, paired.x_scores)
        same_array(x, paired_x)
        same_array(y, paired_y)

        var table = ColumnTable(original_x, names)
        var table_y = original_y.copy()
        var labeled = model.fit_transform_x_table_inplace(table, table_y)
        assert_equal(model.feature_names_in_.value(), names)
        assert_equal(labeled.schema().names, components)
        assert_equal(labeled.schema().dtypes, ["float64", "float64"])
        same_array(labeled.values(), dense)
        same_array(table.values(), x)
        same_array(table_y, y)

        var runtime_x = original_x.copy()
        var runtime_y = original_y.copy()
        var runtime = model.fit_transform_x_output_inplace(runtime_x, runtime_y)
        assert_true(runtime.isa[Matrix]())
        same_array(runtime[Matrix], dense)
        same_array(runtime_x, x)
        same_array(runtime_y, y)

        var mixed = split_columns(original_x, names)
        var mixed_y = original_y.copy()
        _ = model.set_output(transform="table")
        var selected = model.fit_transform_x_output_inplace(mixed, mixed_y)
        assert_true(selected.isa[OutputTable]())
        ref output = selected[OutputTable]
        assert_equal(model.feature_names_in_.value(), names)
        assert_equal(output.schema().names, components)
        var mixed_values = mixed._numeric_input()
        same_array(mixed_values, original_x)
        emit(model.name(), configured_copy, "mixed", components, output.values(), mixed_values, mixed_y)


def check_plssvd[dtype: DType]() raises:
    var original_x = inputs[dtype]()
    var original_y = targets[dtype](False)
    var names: List[String] = ["mass", "âge", "taux"]
    for configured_copy in [True, False]:
        var model = PLSSVD[dtype](2, copy=configured_copy)
        var x = original_x.copy()
        var y = original_y.copy()
        var dense = model.fit_transform_x_inplace(x, y)
        var components = model.get_feature_names_out()
        emit(model.name(), configured_copy, "array", components, dense, x, y)

        var table = ColumnTable(original_x, names)
        var table_y = original_y.copy()
        var labeled = model.fit_transform_x_table_inplace(table, table_y)
        assert_equal(model.feature_names_in_.value(), names)
        assert_equal(labeled.schema().names, components)
        same_array(labeled.values(), dense)
        same_array(table.values(), x)
        same_array(table_y, y)

        var mixed = split_columns(original_x, names)
        var mixed_y = original_y.copy()
        _ = model.set_output(transform="table")
        var selected = model.fit_transform_x_output_inplace(mixed, mixed_y)
        ref output = selected[OutputTable]
        assert_equal(model.feature_names_in_.value(), names)
        assert_equal(output.schema().names, components)
        var mixed_values = mixed._numeric_input()
        same_array(mixed_values, original_x)
        emit(model.name(), configured_copy, "mixed", components, output.values(), mixed_values, mixed_y)


def main() raises:
    check_pls(PLSRegression(2), True)
    check_pls(PLSCanonical(2), False)
    check_pls(CCA(2), False)
    check_pls(PLSRegression[DType.float32](2), True)
    check_plssvd[DType.float64]()
    check_plssvd[DType.float32]()
