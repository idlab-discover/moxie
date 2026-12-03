"""Emit online dictionary fits and transforms for the pinned oracle."""
from std.sys import argv
from std.testing import assert_equal
from numojo import NDArray, Shape
from moxie.decomposition import MiniBatchDictionaryLearning, dict_learning_online
from moxie.decomposition_serialization import MiniBatchDictionaryLearningSchema
from moxie.serialization import dumps, loads
from decomposition_testing import read_matrix, emit


def report[dtype: DType](step: Int, dictionary: NDArray[dtype], cost: Float64) raises:
    print("callback_step", step)
    print("callback_cost", cost)


def restore[dtype: DType](model: MiniBatchDictionaryLearning[dtype]) raises -> MiniBatchDictionaryLearning[dtype]:
    comptime Schema = MiniBatchDictionaryLearningSchema[dtype]
    return Schema.decode(loads(dumps(Schema.encode(model))))


def evaluate[dtype: DType]() raises:
    var args = argv()
    var x = read_matrix[dtype](String(args[2]))
    var held = read_matrix[dtype](String(args[3]))
    var initial: Optional[NDArray[dtype]] = None
    if args[19] == "1":
        initial = read_matrix[dtype](String(args[4]))
    var mode = String(args[5])
    var count: Optional[Int] = None
    if args[6] != "none":
        count = Int(args[6])
    var atoms = count.or_else(x.shape[1])
    var alpha = Float64(String(args[7]))
    var method = String(args[8])
    var transform = String(args[9])
    var steps = Int(args[10])
    var size = Int(args[11])
    var shuffle = args[12] == "1"
    var tol = Float64(String(args[13]))
    var patience: Optional[Int] = None
    if args[14] != "none":
        patience = Int(args[14])
    var split = args[15] == "1"
    var positive_code = args[16] == "1"
    var positive_dict = args[17] == "1"
    var solver_iter = Int(args[18])

    if mode == "function" or mode == "dictionary_only":
        var result = dict_learning_online(
            x, count, alpha=alpha, max_iter=steps, return_code=mode == "function",
            dict_init=initial, callback=report[dtype], batch_size=size, shuffle=shuffle,
            method=method, random_state=12, positive_code=positive_code,
            positive_dict=positive_dict, method_max_iter=solver_iter, tol=tol,
            max_no_improvement=patience,
        )
        assert_equal(result.dictionary.shape, Shape(atoms, x.shape[1]))
        emit("components", result.dictionary)
        if result.code:
            assert_equal(result.code.value().shape, Shape(x.shape[0], atoms))
            emit("train_code", result.code.value())
        return

    var model = MiniBatchDictionaryLearning[dtype](
        count, alpha=alpha, max_iter=steps, dict_init=initial, callback=report[dtype],
        batch_size=size, shuffle=shuffle, fit_algorithm=method,
        transform_algorithm=transform, transform_alpha=0.23, random_state=12,
        split_sign=split, tol=tol, max_no_improvement=patience,
        positive_code=positive_code, positive_dict=positive_dict, transform_max_iter=solver_iter,
    )
    var output_width = 2 * atoms if split else atoms
    if mode == "partial":
        model.callback = None
        model = restore(model)
        _ = model.partial_fit(x)
        model = restore(model)
        _ = model.partial_fit(held)
        model = restore(model)
        _ = model.partial_fit(x)
    elif mode == "fit_partial":
        _ = model.fit(x)
        model.callback = None
        model = restore(model)
        _ = model.partial_fit(held)
    else:
        var train: NDArray[dtype] = model.fit_transform(x)
        assert_equal(train.shape, Shape(x.shape[0], output_width))
        emit("train_code", train)
    model.callback = None
    model = restore(model)
    assert_equal(model.components_.shape, Shape(atoms, x.shape[1]))
    emit("components", model.components_)
    print("n_steps", model.n_steps_)
    print("n_iter", model.n_iter_)
    print("n_features", model.get_n_features_in())
    var codes: NDArray[dtype] = model.transform(held)
    assert_equal(codes.shape, Shape(held.shape[0], output_width))
    emit("held_code", codes)
    var reconstruction: NDArray[dtype] = model.inverse_transform(codes)
    assert_equal(reconstruction.shape, held.shape)
    emit("inverse", reconstruction)
    var names = model.get_feature_names_out()
    for i in range(len(names)):
        print(String("name", i), names[i])


def main() raises:
    if argv()[1] == "f32":
        evaluate[DType.float32]()
    else:
        evaluate[DType.float64]()
