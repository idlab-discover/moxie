from std.sys import argv

from numojo import Item, NDArray, Shape
from moxie.utils._random import RandomState
from moxie.ensemble import BaggingClassifier
from moxie.linear_model import RidgeClassifier
from moxie.tree import DecisionTreeClassifier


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
    var y = NDArray[DType.int64](Shape(48))
    var weights = NDArray[DType.float64](Shape(48))
    for i in range(48):
        for j in range(4):
            X[Item(i, j)] = (
                Float64(((i + 1) * (j + 7) * (i + j + 3) + j * 17) % 131) / 8
            )
        y[Item(i)] = Int64(10 * ((i * i * 17 + 3 * i + 1) % 53 % 3) - 7)
        weights[Item(i)] = Float64(i % 5)
        if mode == "single":
            y[Item(i)] = -7
    if mode == "ridge":
        for i in range(48):
            y[Item(i)] = 10 if X[Item(i, 0)] > 7 else -4
        var model = BaggingClassifier[
            label_dtype=DType.int64, E=RidgeClassifier[]
        ](
            RidgeClassifier(solver="svd"),
            5,
            random_state=37,
            max_samples=0.75,
        )
        _ = model.fit(X, y)
        emit("decision", model.decision_function(X))
        emit("predict", model.predict(X))
        emit("proba", model.predict_proba(X))
        emit("log_proba", model.predict_log_proba(X))
        return
    var tree = DecisionTreeClassifier[
        label_dtype=DType.int64, feature_dtype=DType.float64
    ](
        max_depth=3,
        min_samples_leaf=2,
    )
    var model = BaggingClassifier[label_dtype=DType.int64, E=type_of(tree)](
        tree,
        1 if mode == "missing_oob" else 7,
        random_state=37,
        max_samples=0.65,
        max_features=0.75,
        bootstrap=mode != "pasting",
        bootstrap_features=mode == "weighted",
        warm_start=mode == "warm",
        oob_score=mode in ("oob", "weighted", "missing_oob"),
    )
    var rng = RandomState(37)
    if mode == "weighted":
        _ = model.fit(X, y, sample_weight=weights)
    elif mode == "borrowed":
        _ = model.fit_with_random_state(X, y, rng)
        print("next", rng.randint(0, 2147483647))
    else:
        _ = model.fit(X, y)
    if mode == "warm":
        _ = model.set_params(n_estimators=12).fit(X, y)
    emit("classes", model.classes_())
    emit("predict", model.predict(X))
    emit("proba", model.predict_proba(X))
    emit("log_proba", model.predict_log_proba(X))
    print("score", model.score(X, y, sample_weight=weights^))
    for member in model.estimators_:
        print("seed", member.get_params().random_state.value())
    for cols in model.estimators_features_:
        emit("features", cols)
    for rows in model.estimators_samples_():
        emit("rows", rows)
    if model.oob_decision_function_:
        emit("oob", model.oob_decision_function_.value())
        print("oob_score", model.oob_score_.value())
