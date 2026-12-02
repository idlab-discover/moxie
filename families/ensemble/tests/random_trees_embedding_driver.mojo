from std.sys import argv

from numojo import Item, NDArray, Shape, Strides
from moxie.utils._random import RandomState
from moxie.compose import ColumnTable
from moxie.ensemble import RandomTreesEmbedding
from moxie.tree._classes import SampleCount


def emit[dtype: DType](tag: String, array: NDArray[dtype]) raises:
    var words = List[String](capacity=array.size)
    for i in range(array.size):
        words.append(String(array.unsafe_get(i)))
    print(tag, " ".join(words))


def run[dtype: DType](mode: String) raises:
    var n = 1 if mode == "single" else 32
    var storage = NDArray[dtype](Shape(n, 6))
    var X = storage.view_with_layout(Shape(n, 3), Strides(6, 2), 1)
    var weights = NDArray[DType.float64](Shape(n))
    for i in range(n):
        for j in range(3):
            var cell = ((i + 1) * (j + 2) * (i + j + 7) + j) % 107
            X[Item(i, j)] = Scalar[dtype](Float64(cell) / 8)
            if mode == "missing" and (i + 3 * j) % 8 == 0:
                X[Item(i, j)] = Scalar[dtype](Float64("nan"))
            if mode == "constant":
                X[Item(i, j)] = 1
        weights[Item(i)] = Float64(i % 5)

    var model = RandomTreesEmbedding[dtype](
        4, sparse_output=False, random_state=31, n_jobs=-1,
        verbose=2 if mode == "verbose" else 0,
        warm_start=mode in ("warm", "warm-borrowed", "warm-renew-vocab"),
    )
    if mode == "bounded":
        var params = model.get_params()
        params.max_depth = None
        params.max_leaf_nodes = 7
        params.min_samples_leaf = SampleCount(0.1)
        params.min_samples_split = SampleCount(0.25)
        params.min_weight_fraction_leaf = 0.1
        params.min_impurity_decrease = 0.005
        _ = model.set_params(params)

    var rng = RandomState(31)
    var embedded: NDArray[DType.float64]
    if mode in ("weighted", "bounded"):
        embedded = model.fit_transform(X, sample_weight=weights)
    elif mode in ("borrowed", "warm-borrowed"):
        _ = model.fit_with_random_state(X, rng)
        if mode == "warm-borrowed":
            _ = model.set_params(n_estimators=7).fit_with_random_state(X, rng)
        embedded = model.transform(X)
        print("next", rng.randint(0, 2147483647))
    elif mode == "named":
        var table = ColumnTable(X, ["first", "second", "third"])
        embedded = model.fit_transform(table)
        print("inputs", " ".join(model.feature_names_in_.value()))
    else:
        embedded = model.fit_transform(X)
        if mode == "warm":
            embedded = model.set_params(n_estimators=7).fit_transform(X)
        if mode == "warm-renew-vocab":
            X = X.view_with_layout(Shape(1, 3), X.strides, X.offset)
            embedded = model.fit_transform(X)

    var leaves = model.apply(X)
    var mapped = model.transform(X)
    print("shape", embedded.shape[0], embedded.shape[1])
    print("apply-shape", leaves.shape[0], leaves.shape[1])
    emit("embedding", embedded)
    emit("transform", mapped)
    emit("apply", leaves)
    emit("importances", model.get_feature_importances())
    print("names", " ".join(model.get_feature_names_out()))
    print("outputs", model.n_outputs_)
    print("features", model.get_n_features_in())
    for tree in model.estimators_():
        print("seed", tree.get_params().random_state.value())
    for rows in model.estimators_samples_():
        emit("rows", rows)


def main() raises:
    var mode = String(argv()[1])
    if mode == "float32":
        run[DType.float32](mode)
    else:
        run[DType.float64](mode)
