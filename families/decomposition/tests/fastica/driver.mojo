"""Driver: f32|f64 X.txt W0.txt held_out.txt k(-1=None) algorithm whiten fun alpha max_iter tol solver seed use_w_init mode(fit|fit_transform|function) [named]."""
from std.sys import argv
from std.testing import assert_equal
from numojo import NDArray, Shape
from moxie.compose import ColumnTable
from moxie.decomposition import FastICA, fastica
from moxie.decomposition._fastica import WhitenOption
from moxie.decomposition_serialization import FastICASchema
from moxie.serialization import dumps, loads
from moxie.warnings import FitWarning
from decomposition_testing import emit, emit_scalar, read_matrix


def emit_warnings(warnings: List[FitWarning]) raises:
    emit_scalar("warning_count", Float64(len(warnings)))
    for i in range(len(warnings)):
        var key = String(i)
        for byte in warnings[i].category.as_bytes():
            emit_scalar("warning_category_" + key, Float64(byte))
        for byte in warnings[i].message.as_bytes():
            emit_scalar("warning_message_" + key, Float64(byte))


def emit_matrix[dtype: DType](
    name: String, matrix: NDArray[dtype], rows: Int, columns: Int
) raises:
    assert_equal(matrix.shape, Shape(rows, columns), name)
    emit(name, matrix)


def evaluate[dtype: DType]() raises:
    var args = argv()
    var x = read_matrix[dtype](String(args[2]))
    var k: Optional[Int] = None
    if Int(args[5]) >= 0: k = Int(args[5])
    var whiten = WhitenOption(String(args[7]))
    var whitening_enabled = String(args[7]) != "false"
    if not whitening_enabled:
        whiten = WhitenOption(False)
    var fun_args: Optional[Dict[String, Float64]] = None
    if Float64(String(args[9])) != 1.0:
        var d = Dict[String, Float64]()
        d["alpha"] = Float64(String(args[9]))
        fun_args = d^
    var w_init: Optional[NDArray[DType.float64]] = None
    if Int(args[14]) == 1: w_init = read_matrix[DType.float64](String(args[3]))
    var mode = String(args[15])
    if mode == "function":
        var result = fastica(x, k, algorithm=String(args[6]), whiten=whiten, fun=String(args[8]), fun_args=fun_args,
            max_iter=Int(args[10]), tol=Float64(String(args[11])), w_init=w_init, whiten_solver=String(args[12]),
            random_state=Int(args[13]))
        if result.K: emit("K", result.K.value())
        emit("W", result.W)
        emit("sources", result.S.value())
        if result.X_mean: emit("mean", result.X_mean.value())
        emit_scalar("n_iter", Float64(result.n_iter))
        emit_warnings(result.fit_warnings)
        return
    var model = FastICA[dtype](k, algorithm=String(args[6]), whiten=whiten, fun=String(args[8]), fun_args=fun_args,
        max_iter=Int(args[10]), tol=Float64(String(args[11])), w_init=w_init, whiten_solver=String(args[12]),
        random_state=Int(args[13]))
    var features = x.shape[1]
    var samples = x.shape[0]
    var rank = features
    if whitening_enabled:
        rank = min(samples, features)
        if k:
            rank = min(rank, k.value())
    var named = len(args) == 17 and args[16] == "named"
    var names = List[String](capacity=features)
    if named:
        for i in range(features):
            names.append("feature" + String(i))
        var table = ColumnTable(x, names)
        if mode == "fit_transform":
            emit_matrix("sources", model.fit_transform(table), samples, rank)
        else:
            _ = model.fit(table)
    elif mode == "fit_transform":
        emit_matrix("sources", model.fit_transform(x), samples, rank)
    else:
        _ = model.fit(x)
    comptime Schema = FastICASchema[dtype]
    model = Schema.decode(loads(dumps(Schema.encode(model))))
    emit_matrix("components", model.components_.value(), rank, features)
    emit_matrix("mixing", model.mixing_.value(), features, rank)
    if model.mean_: emit("mean", model.mean_.value())
    if model.whitening_:
        emit_matrix("whitening", model.whitening_.value(), rank, features)
    emit_scalar("n_iter", Float64(model.n_iter_))
    emit_warnings(model.fit_warnings)
    var projected = model.transform(ColumnTable(x, names)) if named else model.transform(x)
    emit_matrix("transform", projected, samples, rank)
    emit_matrix("inverse", model.inverse_transform(projected), samples, features)
    var held_out = read_matrix[dtype](String(args[4]))
    var held_projection: NDArray[dtype]
    if named:
        ref fitted_names = model.feature_names_in_.value()
        var output_names = model.get_feature_names_out(names.copy())
        for i in range(len(fitted_names)):
            print("input_name_" + String(i), fitted_names[i])
        for i in range(len(output_names)):
            print("output_name_" + String(i), output_names[i])
        held_projection = model.transform(ColumnTable(held_out, names), copy=False)
    else:
        held_projection = model.transform(held_out, copy=False)
    emit_matrix("held_out", held_projection, held_out.shape[0], rank)
    emit_matrix(
        "held_inverse", model.inverse_transform(held_projection, copy=False),
        held_out.shape[0], features,
    )
    emit_matrix(
        "held_inplace", model.transform_inplace(held_out), held_out.shape[0], rank,
    )
    emit_matrix("held_after", held_out, held_out.shape[0], features)


def main() raises:
    if argv()[1] == "f32": evaluate[DType.float32]()
    else: evaluate[DType.float64]()
