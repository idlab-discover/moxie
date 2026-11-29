"""Native differential driver: driver f32|f64 X.txt k algorithm n_iter n_oversamples normalizer seed tol [named]."""
from std.sys import argv
from numojo import NDArray
from moxie.compose import ColumnTable
from moxie.decomposition import TruncatedSVD
from moxie.decomposition_serialization import TruncatedSVDSchema
from moxie.serialization import dumps, loads
from decomposition_testing import emit, read_matrix


def evaluate[dtype: DType]() raises:
    var args = argv()
    var x = read_matrix[dtype](String(args[2]))
    var model = TruncatedSVD[dtype](Int(args[3]), algorithm=String(args[4]), n_iter=Int(args[5]),
        n_oversamples=Int(args[6]), power_iteration_normalizer=String(args[7]),
        random_state=Int(args[8]), tol=Float64(String(args[9])))
    comptime Schema = TruncatedSVDSchema[dtype]
    var named = len(args) == 11 and args[10] == "named"
    var names = List[String](capacity=x.shape[1])
    var scores: NDArray[dtype]
    if named:
        for i in range(x.shape[1]):
            names.append("feature" + String(i))
        scores = model.fit_transform(ColumnTable(x, names))
    else:
        scores = model.fit_transform(x)
    model = Schema.decode(loads(dumps(Schema.encode(model))))
    emit("fit_transform", scores)
    emit("components", model.components_.value())
    emit("variance", model.explained_variance_.value())
    emit("ratio", model.explained_variance_ratio_.value())
    emit("singular", model.singular_values_.value())
    var projected: NDArray[dtype]
    if named:
        projected = model.transform(ColumnTable(x, names))
        ref fitted_names = model.feature_names_in_.value()
        var output_names = model.get_feature_names_out(names^)
        for i in range(len(fitted_names)):
            print("input_name_" + String(i), fitted_names[i])
        for i in range(len(output_names)):
            print("output_name_" + String(i), output_names[i])
    else:
        projected = model.transform(x)
    emit("transform", projected)
    emit("inverse", model.inverse_transform(projected))


def main() raises:
    if argv()[1] == "f32": evaluate[DType.float32]()
    else: evaluate[DType.float64]()
