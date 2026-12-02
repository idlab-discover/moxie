from std.sys import argv

from numojo import Item, NDArray, Shape
from moxie.utils._random import RandomState
from moxie.ensemble import IsolationContamination, IsolationForest, IsolationMaxSamples


def emit[dtype: DType](tag: String, array: NDArray[dtype]) raises:
    var values = List[String](capacity=array.size)
    for i in range(array.size):
        values.append(String(array[Item(i)]))
    print(tag, " ".join(values))


def main() raises:
    var mode = String(argv()[1])
    var n = 311 if mode == "auto" else (1 if mode == "single" else 48)
    var X = NDArray[DType.float64](Shape(n, 4))
    var weights = NDArray[DType.float64](Shape(n))
    for i in range(n):
        for j in range(4):
            X[Item(i, j)] = Float64(((i + 1) * (j + 7) * (i + j + 3) + j * 17) % 131) / 8
            if mode == "missing" and (i + j * 2) % 11 == 0:
                X[Item(i, j)] = Float64("nan")
        weights[Item(i)] = Float64(i % 5)

    var max_samples = IsolationMaxSamples("auto")
    if mode in ("weighted", "features", "missing"):
        max_samples = IsolationMaxSamples(0.65)
    elif mode == "clip":
        max_samples = IsolationMaxSamples(999)
    var contamination = IsolationContamination("auto")
    if mode in ("weighted", "features", "missing"):
        contamination = IsolationContamination(0.17)
    var model = IsolationForest(
        n_estimators=7, random_state=37, max_samples=max_samples,
        contamination=contamination, bootstrap=mode == "weighted",
        warm_start=mode in ("warm", "warm-offset", "warm-borrowed"),
        n_jobs=-1,
    )
    if mode in ("features", "missing"):
        var params = model.get_params()
        params.max_features = 0.5
        _ = model.set_params(params)
    var rng = RandomState(37)
    if mode == "weighted":
        _ = model.fit(X, sample_weight=weights)
    elif mode in ("borrowed", "warm-borrowed"):
        _ = model.fit_with_random_state(X, rng)
    else:
        _ = model.fit(X)
    if mode == "warm":
        _ = model.set_params(n_estimators=12).fit(X)
    if mode == "warm-borrowed":
        _ = model.set_params(n_estimators=12).fit_with_random_state(X, rng)
    if mode in ("borrowed", "warm-borrowed"):
        print("next", rng.randint(0, 2147483647))
    if mode == "warm-offset":
        _ = model.set_params(contamination=IsolationContamination(0.33)).fit(X)
    print("max_samples", model.max_samples_)
    print("offset", model.offset_)
    emit("scores", model.score_samples(X))
    emit("decision", model.decision_function(X))
    emit("predict", model.predict(X))
    for member in model.estimators_:
        print("seed", member.get_params().random_state.value())
        print("depth", member.get_depth())
    for cols in model.estimators_features_:
        emit("features", cols)
    for rows in model.estimators_samples_():
        emit("rows", rows)
