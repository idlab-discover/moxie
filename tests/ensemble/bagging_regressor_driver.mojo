from std.sys import argv

from numojo import Item, NDArray, Shape
from moxie.utils._random import RandomState
from moxie.ensemble import BaggingRegressor
from moxie.tree import DecisionTreeRegressor


def emit[dtype: DType](tag: String, array: NDArray[dtype]) raises:
    var values = List[String](capacity=array.size)
    for i in range(array.shape[0]):
        if array.ndim == 1:
            values.append(String(array[Item(i)]))
        else:
            for j in range(array.shape[1]):
                values.append(String(array[Item(i, j)]))
    print(tag, " ".join(values))


def main() raises:
    var mode = String(argv()[1])
    var X = NDArray[DType.float64](Shape(48, 4))
    var y = NDArray[DType.float64](Shape(48))
    var y_multi = NDArray[DType.float64](Shape(48, 2))
    var weights = NDArray[DType.float64](Shape(48))
    for i in range(48):
        for j in range(4):
            X[Item(i, j)] = Float64(((i + 1) * (j + 7) * (i + j + 3) + j * 17) % 131) / 8
        y[Item(i)] = Float64((i * i * 17 + 3 * i + 1) % 53) / 4
        y_multi[Item(i, 0)] = y[Item(i)]
        y_multi[Item(i, 1)] = Float64((i * 29 + 13) % 71) / 16
        weights[Item(i)] = Float64(i % 5)
    var tree = DecisionTreeRegressor[DType.float64](max_depth=3, min_samples_leaf=2)
    var model = BaggingRegressor(
        tree, 7, random_state=37,
        max_samples=0.65, max_features=0.75,
        bootstrap=mode != "pasting",
        bootstrap_features=mode == "weighted",
        warm_start=mode == "warm",
        oob_score=mode in ("oob", "weighted"),
    )
    var rng = RandomState(37)
    if mode == "weighted":
        _ = model.fit(X, y, sample_weight=weights)
    elif mode == "multi":
        _ = model.fit(X, y_multi)
    elif mode == "borrowed":
        _ = model.fit_with_random_state(X, y, rng)
        print("next", rng.randint(0, 2147483647))
    else:
        _ = model.fit(X, y)
    if mode == "warm":
        _ = model.set_params(n_estimators=12).fit(X, y)
    emit("predict", model.predict(X))
    print("score", model.score(X, y_multi) if mode == "multi" else model.score(X, y))
    for member in model.estimators_:
        print("seed", member.get_params().random_state.value())
    for cols in model.estimators_features_:
        emit("features", cols)
    var rows = model.estimators_samples_()
    for indices in rows:
        emit("rows", indices)
    if model.oob_prediction_:
        emit("oob", model.oob_prediction_.value())
        print("oob_score", model.oob_score_.value())
