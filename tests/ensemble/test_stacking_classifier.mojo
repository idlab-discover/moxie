from std.memory import bitcast
from std.sys import argv
from std.testing import (
    TestSuite, assert_equal, assert_false, assert_raises, assert_true,
)

from moxie.utils.multiclass import StringTarget
from moxie.base import DecisionFunction, ProbabilityPredictor, clone
from moxie.ensemble import StackingCV, StackingClassifier
from moxie.linear_model import LogisticRegression
from moxie.model_selection import IndexSplit, StratifiedKFold
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import SVC
from moxie.tree import DecisionTreeClassifier

from numojo import NDArray, Shape, Strides, full

comptime Values = NDArray[DType.float64]
comptime Codes = NDArray[DType.int64]
comptime Linear = LogisticRegression[]
comptime Tree = DecisionTreeClassifier[feature_dtype=DType.float64]
comptime Kernel = SVC[Int64]
comptime Stacking = StackingClassifier[DType.float64, Linear, Tree]


def _tree() raises -> Tree:
    return Tree(max_depth=2, random_state=17)


def _stacking() raises -> Stacking:
    return Stacking(["linear", "tree"], (Linear(tol=1e-9, max_iter=500), _tree()))


def _training_data() raises -> Tuple[Values, Codes]:
    var X = Values(Shape(18, 1))
    var y = Codes(Shape(18))
    for row in range(18):
        X.unsafe_set(row, Float64(row))
        y.unsafe_set(row, Int64(row // 9) + 9007199254740993)
    return (X^, y^)


def test_lifecycle_binary_probabilities_and_names() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var model = _stacking()
    assert_true(model.has_predict_proba())
    with assert_raises(contains="NotFittedError: This StackingClassifier instance is not fitted yet."):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError: This StackingClassifier instance is not fitted yet."):
        _ = model.classes_()
    with assert_raises(contains="requires a target"):
        _ = model.fit_transform(X)
    var meta = model.fit_transform(X, y.copy())
    assert_equal(meta.shape, Shape(18, 2))
    assert_equal(model.stack_method_(), ["predict_proba", "predict_proba"])
    assert_equal(model.classes_().item(0), y.item(0))
    assert_equal(model.predict(X).item(0), y.item(0))
    assert_equal(model.predict(X).item(17), y.item(17))
    var fitted = model.named_estimators_[0]("linear")
    assert_equal(meta.item(4, 0), fitted.value().predict_proba(X).item(4, 1))
    with assert_raises(contains="name does not match"):
        _ = model.named_estimators_[0]("tree")
    with assert_raises(contains="ValueError: X has 2 features, but StackingClassifier is expecting 1 features as input."):
        _ = model.transform(full[DType.float64](Shape(18, 2), 0))
    var snapshot = model.copy()
    var params = model.get_params()
    assert_false(params.estimators[0].__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())

    params.dropped = ["linear"]
    params.passthrough = True
    params.stack_method = "predict"
    _ = model.set_params(params).fit(X, y.reshape(Shape(18, 1)))
    assert_false(Bool(model.estimators_[0]()))
    assert_equal(model.stack_method_(), ["predict"])
    assert_equal(model.get_feature_names_out(Optional[List[String]](["raw"])), [
        "stackingclassifier_tree", "raw",
    ])
    assert_equal(model.transform(X).item(17, 1), X.item(17, 0))
    assert_equal(snapshot.transform(X).item(4, 0), meta.item(4, 0))


def test_rejections_leave_fitted_state_intact() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var model = _stacking()
    _ = model.fit(X, y)
    var previous = model.predict(X)
    var params = model.get_params()
    params.stack_method = "decision_function"
    with assert_raises(contains="tree does not support decision_function"):
        _ = model.set_params(params).fit(X, y)
    params.stack_method = "invalid"
    with assert_raises(contains="invalid stack_method"):
        _ = model.set_params(params).fit(X, y)
    params.stack_method = "auto"
    with assert_raises(contains="one sample weight"):
        _ = model.set_params(params).fit(X, y, sample_weight=X)
    with assert_raises(contains="single classification target"):
        _ = model.fit(X, y.reshape(Shape(9, 2)))
    var indices = full[DType.int64](Shape(1), 0)
    var splits = List[IndexSplit]()
    splits.append(IndexSplit(indices.copy(), indices^))
    params.cv = StackingCV(splits)
    with assert_raises(contains="partition"):
        _ = model.set_params(params).fit(X, y)
    assert_equal(model.predict(X).item(0), previous.item(0))
    assert_equal(model.get_feature_names_out(), ["stackingclassifier_linear", "stackingclassifier_tree"])


def test_prefit_and_custom_final() raises:
    var data = _training_data()
    ref X = data[0]
    var y = Codes(Shape(18))
    for row in range(18):
        y.unsafe_set(row, Int64(5 + row // 9))
    var linear = Linear()
    _ = linear.fit(X, y)
    comptime Custom = StackingClassifier[DType.float64, Linear, Final=Tree]
    comptime assert conforms_to(Custom, ProbabilityPredictor)
    comptime assert not conforms_to(Custom, DecisionFunction)
    var model = Custom(
        ["linear"], (linear.copy(),), _tree(),
        cv=StackingCV("prefit"), stack_method="predict",
    )
    var meta = model.fit_transform(X, y.copy())
    assert_equal(meta.item(17, 0), Float64(linear.predict(X).item(17)))
    assert_equal(model.predict(X).item(17), y.item(17))
    assert_equal(model.predict_proba(X).item(17, 1), 1.0)
    var unfitted = clone(model)
    assert_false(unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError: This LogisticRegression instance is not fitted yet."):
        _ = unfitted.fit(X, y)


def test_string_labels_and_strided_float32() raises:
    comptime Tree32 = DecisionTreeClassifier[feature_dtype=DType.float32]
    comptime Stack32 = StackingClassifier[DType.float32, Tree32, string_labels=True]
    var storage = NDArray[DType.float32](Shape(18, 2))
    var labels = List[String]()
    for row in range(18):
        storage.unsafe_set(row * 2 + 1, Float32(row))
        labels.append("z" if row < 9 else "a")
    var X = storage.view_with_layout(Shape(18, 1), Strides(-2, 1), 35)
    var y = StringTarget(labels)
    var model = Stack32(
        ["tree"], (Tree32(max_depth=1, random_state=17),),
        cv=StackingCV(3), passthrough=True,
    )
    var meta = model.fit_transform(X, y.copy())
    assert_equal(model.get_classes().values(), ["a", "z"])
    assert_equal(model.predict(X).values(), y.values())
    for row in range(18):
        assert_equal(meta.item(row, 1), Float64(17 - row))


def test_pipeline_composition() raises:
    var data = _training_data()
    ref X = data[0]
    ref y = data[1]
    var model = make_pipeline(StandardScaler[DType.float64](), _stacking())
    _ = model.fit(X, y)
    assert_equal(model.predict(X).item(0), y.item(0))
    assert_equal(model.predict(X).item(17), y.item(17))


def _emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))



def _emit_responses(predictions: Codes, probabilities: Values, decisions: Values, score: Float64) raises:
    for row in range(predictions.size):
        print(predictions.item(row))
    _emit(probabilities)
    _emit(decisions)
    print(bitcast[DType.int64](score))


def _parity(path: String) raises:
    var source = open(path, "r").read()
    var fields = source.split()
    var n = atol(String(fields[0]))
    var p = atol(String(fields[1]))
    var mode = atol(String(fields[2]))
    var X = Values(Shape(n, p))
    var y = Codes(Shape(n))
    var weights = Values(Shape(n))
    var offset = 3
    for i in range(X.size):
        X.unsafe_set(i, bitcast[DType.float64](Int64(atol(String(fields[offset + i])))))
    offset += X.size
    for row in range(n):
        y.unsafe_set(row, Int64(atol(String(fields[offset + row]))))
        weights.unsafe_set(row, bitcast[DType.float64](Int64(atol(String(fields[offset + n + row])))))
    if mode == 2:
        comptime Mixed = StackingClassifier[DType.float64, Tree, Kernel]
        var model = Mixed(
            ["tree", "svc"], (_tree(), Kernel(kernel="linear", tol=1e-8)),
            final_estimator=Linear(tol=1e-9, max_iter=500),
        )
        var meta = model.fit_transform(X, y.copy())
        _emit(meta)
        _emit_responses(
            model.predict(X), model.predict_proba(X), model.decision_function(X),
            model.score(X, y, weights.copy()),
        )
        for name in model.get_feature_names_out():
            print(name)
        for method in model.stack_method_():
            print(method)
        return

    var model = _stacking()
    var params = model.get_params()
    params.final_estimator = Linear(tol=1e-9, max_iter=500)
    if mode == 1:
        params.cv = StackingCV(StratifiedKFold(4, shuffle=True, random_state=17))
        params.passthrough = True
    elif mode == 3:
        params.stack_method = "predict"
        params.cv = StackingCV("prefit")
        _ = params.estimators[0].fit(X, y)
        _ = params.estimators[1].fit(X, y.astype[DType.float64]())
    elif mode == 4:
        params.cv = StackingCV(3)
        params.dropped = ["tree"]
    _ = model.set_params(params)
    var meta: Values
    if mode == 1:
        meta = model.fit_transform(X, y, sample_weight=weights)
    else:
        meta = model.fit_transform(X, y.copy())
    _emit(meta)
    _emit_responses(
        model.predict(X), model.predict_proba(X), model.decision_function(X),
        model.score(X, y, weights.copy()),
    )
    for name in model.get_feature_names_out():
        print(name)
    for method in model.stack_method_():
        print(method)


def main() raises:
    if len(argv()) == 2:
        _parity(String(argv()[1]))
    else:
        TestSuite.discover_tests[__functions_in_module()]().run()
