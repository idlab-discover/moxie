"""Emit SparsePCA fitted attributes and projections for the pinned oracle."""
from std.sys import argv
from std.testing import assert_equal
from numojo import NDArray, Shape
from moxie.decomposition import SparsePCA, MiniBatchSparsePCA
from moxie.decomposition_serialization import SparsePCASchema, MiniBatchSparsePCASchema
from moxie.serialization import dumps, loads
from decomposition_testing import emit, read_matrix


def callback[dtype: DType](step: Int, dictionary: NDArray[dtype], cost: Float64) raises:
    print("callback_step", step)
    print("callback_cost", cost)


def report[dtype: DType](
    train: NDArray[dtype], code: NDArray[dtype], inverse: NDArray[dtype],
    held: NDArray[dtype], components: NDArray[dtype], mean: NDArray[dtype],
    n_iter: Int, n_components: Int, n_features: Int, names: List[String],
) raises:
    assert_equal(code.shape, Shape(held.shape[0], n_components))
    assert_equal(inverse.shape, held.shape)
    assert_equal(components.shape, Shape(n_components, n_features))
    assert_equal(mean.shape, Shape(n_features))
    emit("train", train)
    emit("held", code)
    emit("inverse", inverse)
    emit("components", components)
    emit("mean", mean)
    print("n_iter", n_iter)
    print("n_components", n_components)
    print("n_features", n_features)
    for i in range(len(names)):
        print(String("name", i), names[i])


def evaluate[dtype: DType]() raises:
    var args = argv()
    var x = read_matrix[dtype](String(args[2]))
    var held = read_matrix[dtype](String(args[3]))
    var count: Optional[Int] = None
    if args[7] != "none":
        count = Int(args[7])
    var alpha = Float64(String(args[8]))
    var ridge = Float64(String(args[9]))
    var method = String(args[10])
    var max_iter = Int(args[11])
    var tol = Float64(String(args[12]))
    if args[6] == "batch":
        comptime Schema = SparsePCASchema[dtype]
        var warm_u: Optional[NDArray[dtype]] = None
        var warm_v: Optional[NDArray[dtype]] = None
        if args[16] == "1":
            warm_u = read_matrix[dtype](String(args[4]))
            warm_v = read_matrix[dtype](String(args[5]))
        var model = SparsePCA[dtype](1)
        _ = model.set_params(
            n_components=Optional(count), alpha=alpha, ridge_alpha=ridge,
            max_iter=max_iter, method=method, tol=tol, random_state=Optional(12),
            U_init=Optional(warm_u^), V_init=Optional(warm_v^),
        )
        var fit_code: NDArray[dtype] = model.fit_transform(x)
        assert_equal(fit_code.shape, Shape(x.shape[0], model.n_components_))
        emit("fit_transform", fit_code)
        model = Schema.decode(loads(dumps(Schema.encode(model))))
        var code = model.transform(x)
        assert_equal(code.shape, Shape(x.shape[0], model.n_components_))
        var held_code: NDArray[dtype] = model.transform(held)
        report(code, held_code, model.inverse_transform(held_code), held, model.components_,
               model.mean_, model.n_iter_, model.n_components_, model.n_features_in_,
               model.get_feature_names_out())
        for error in model.error_:
            print("error", error)
        return

    var patience: Optional[Int] = None
    if args[15] != "none":
        patience = Int(args[15])
    var model = MiniBatchSparsePCA[dtype](1)
    var fit_callback: type_of(model.callback) = callback[dtype]
    _ = model.set_params(
        n_components=Optional(count), alpha=alpha, ridge_alpha=ridge,
        max_iter=max_iter, method=method, tol=tol, random_state=Optional(12),
        batch_size=Int(args[13]), shuffle=args[14] == "1",
        max_no_improvement=Optional(patience), callback=Optional(fit_callback),
    )
    comptime Schema = MiniBatchSparsePCASchema[dtype]
    var fit_code: NDArray[dtype] = model.fit_transform(x)
    assert_equal(fit_code.shape, Shape(x.shape[0], model.n_components_))
    emit("fit_transform", fit_code)
    fit_callback = None
    _ = model.set_params(callback=Optional(fit_callback))
    model = Schema.decode(loads(dumps(Schema.encode(model))))
    var code = model.transform(x)
    assert_equal(code.shape, Shape(x.shape[0], model.n_components_))
    var held_code: NDArray[dtype] = model.transform(held)
    report(code, held_code, model.inverse_transform(held_code), held, model.components_,
           model.mean_, model.n_iter_, model.n_components_, model.n_features_in_,
           model.get_feature_names_out())


def main() raises:
    if argv()[1] == "f32":
        evaluate[DType.float32]()
    else:
        evaluate[DType.float64]()
