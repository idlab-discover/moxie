from std.memory import bitcast
from std.sys import argv
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from moxie.utils.multiclass import StringTarget
from moxie.base import NumericClassifierClasses, ProbabilityAvailability, clone
from moxie.ensemble import RandomForestClassifier, VotingClassifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import DecisionTreeClassifier
from numojo import NDArray, Shape, Strides, full

comptime Values = NDArray[DType.float64]
comptime Codes = NDArray[DType.int64]
comptime Tree = DecisionTreeClassifier[feature_dtype=DType.float64]
comptime Forest = RandomForestClassifier[
    feature_dtype=DType.float64, label_dtype=DType.int64
]
comptime Voting = VotingClassifier[
    DType.float64, Tree, Forest, label_dtype=DType.int64
]


def _model(
    voting: String = "hard",
    var weights: Optional[List[Float64]] = None,
    drop: Bool = False,
    flatten: Bool = True,
) raises -> Voting:
    return Voting(
        ["tree", "forest"],
        (
            Tree(max_depth=1, random_state=17),
            Forest(n_estimators=9, max_depth=3, random_state=21),
        ),
        voting=voting.copy(),
        weights=weights^,
        dropped=["tree"] if drop else List[String](),
        flatten_transform=flatten,
    )


def test_fit_clone_refit_and_validation() raises:
    var X = Values(Shape(6, 1))
    var y = Codes(Shape(6))
    for i in range(6):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(i, Int64(i // 3) + 9007199254740993)
    var model = _model()
    comptime assert conforms_to(Voting, NumericClassifierClasses)
    comptime assert conforms_to(Voting, ProbabilityAvailability)
    assert_false(model.has_predict_proba())
    with assert_raises(contains="NotFittedError: This VotingClassifier instance is not fitted yet."):
        _ = model.classes_()
    with assert_raises(contains="NotFittedError: This VotingClassifier instance is not fitted yet."):
        _ = model.predict(X)
    with assert_raises(contains="requires a target"):
        _ = model.fit_transform(X)
    var hard = model.fit_transform(X, y.copy())
    assert_equal(hard[Codes].shape[1], 2)
    assert_equal(model.classes_().item(0), Int64(9007199254740993))
    assert_equal(model.classes_().item(1), Int64(9007199254740994))
    assert_equal(model.n_features_in_(), 1)
    assert_equal(model.predict(X).item(0), y.item(0))
    assert_equal(model.predict(X).item(5), y.item(5))
    assert_true(Bool(model.named_estimators_[1]("forest")))
    with assert_raises(contains="name does not match"):
        _ = model.named_estimators_[1]("tree")
    with assert_raises(contains="AttributeError"):
        _ = model.predict_proba(X)
    with assert_raises(contains="ValueError: X has 2 features, but VotingClassifier is expecting 1 features as input."):
        _ = model.predict(full[DType.float64](Shape(6, 2), 1))
    with assert_raises(contains="ValueError: input_features should have length equal to number of features (1), got 2"):
        _ = model.get_feature_names_out(Optional[List[String]](["one", "two"]))
    var copied = model.copy()
    var params = model.get_params()
    assert_false(params.estimators[0].__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())
    params.names = ["tree", "tree"]
    with assert_raises(contains="duplicate estimator"):
        _ = model.set_params(params).fit(X, y)
    params.names = ["tree", "forest"]
    params.voting = "invalid"
    with assert_raises(contains="voting must be"):
        _ = model.set_params(params).fit(X, y)
    params.voting = "soft"
    _ = model.set_params(params)
    assert_true(model.has_predict_proba())
    params.dropped = params.names.copy()
    with assert_raises(contains="all estimators are dropped"):
        _ = model.set_params(params).fit(X, y)
    params.dropped = ["tree"]
    _ = model.set_params(params)
    with assert_raises(contains="single classification target"):
        _ = model.fit(X, y.reshape(Shape(3, 2)))
    with assert_raises(contains="one sample weight"):
        _ = model.fit(X, y, sample_weight=X)
    assert_equal(model.classes_().item(0), y.item(0))
    _ = model.fit(
        X,
        y.reshape(Shape(6, 1)),
        sample_weight=full[DType.float64](Shape(6), 1),
    )
    assert_false(Bool(model.estimators_[0]()))
    assert_equal(
        model.get_feature_names_out(),
        ["votingclassifier_forest0", "votingclassifier_forest1"],
    )
    assert_equal(
        copied.get_feature_names_out(),
        ["votingclassifier_tree", "votingclassifier_forest"],
    )


def test_string_labels_and_strided_float32() raises:
    comptime Tree32 = DecisionTreeClassifier[feature_dtype=DType.float32]
    comptime StringVoting = VotingClassifier[
        DType.float32, Tree32, string_labels=True
    ]
    var storage = NDArray[DType.float32](Shape(6, 2))
    for i in range(12):
        storage.unsafe_set(i, Float32(i))
    var X = storage.view_with_layout(Shape(6, 1), Strides(2, 1), 1)
    var y = StringTarget(["z", "z", "z", "a", "a", "a"])
    var model = StringVoting(["tree"], (Tree32(max_depth=1),), voting="soft")
    comptime assert not conforms_to(StringVoting, NumericClassifierClasses)
    _ = model.fit(X, y)
    assert_equal(model.get_classes().values(), ["a", "z"])
    assert_equal(model.predict(X).values(), y.values())
    assert_equal(model.score(X, y), 1.0)
    assert_equal(model.predict_proba(X).item(0, 1), 1.0)


def test_pipeline_and_zero_sum_soft_weights() raises:
    var X = Values(Shape(6, 1))
    var y = Codes(Shape(6))
    for i in range(6):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(i, Int64(i // 3))
    var pipeline = make_pipeline(StandardScaler[DType.float64](), _model())
    _ = pipeline.fit(X, y)
    assert_equal(pipeline.score(X, y), 1.0)
    var model = _model("soft", Optional[List[Float64]]([1, -1]), flatten=False)
    _ = model.fit(X, y)
    with assert_raises(contains="weights sum to zero"):
        _ = model.predict_proba(X)
    with assert_raises(contains="ValueError: get_feature_names_out is not supported when `voting='soft'` and `flatten_transform=False`"):
        _ = model.get_feature_names_out()
    var transformed = model.transform(X)
    assert_equal(transformed[Values].shape, Shape(2, 6, 2))


def _emit(values: Values):
    for i in range(values.size):
        print(bitcast[DType.int64](values.unsafe_get(i)))


def _fixture(path: String) raises:
    var file = open(path, "r")
    var contents = file.read()
    var tokens = contents.strip().split(" ")
    var rows = Int(String(tokens[0]))
    var cols = Int(String(tokens[1]))
    var X = Values(Shape(rows, cols))
    var y = Codes(Shape(rows))
    var sw = Values(Shape(rows))
    var cursor = 2
    for i in range(X.size):
        X.unsafe_set(
            i, bitcast[DType.float64](Int64(Int(String(tokens[cursor]))))
        )
        cursor += 1
    for i in range(rows):
        y.unsafe_set(i, Int64(Int(String(tokens[cursor]))))
        cursor += 1
    for i in range(rows):
        sw.unsafe_set(
            i, bitcast[DType.float64](Int64(Int(String(tokens[cursor]))))
        )
        cursor += 1
    for scenario in range(5):
        var weights: Optional[List[Float64]] = None
        if scenario == 1 or scenario == 2:
            weights = Optional[List[Float64]]([2, 5])
        elif scenario == 3:
            weights = Optional[List[Float64]]([-3, -2])
        elif scenario == 4:
            weights = Optional[List[Float64]]([91, 2])
        var soft = scenario == 1 or scenario == 2 or scenario == 4
        var model = _model(
            "soft" if soft else "hard",
            weights^,
            drop=scenario == 4,
            flatten=scenario != 2,
        )
        if scenario == 0:
            _ = model.fit(X, y)
        else:
            _ = model.fit(X, y, sample_weight=sw)
        var labels = model.classes_()
        for i in range(labels.size):
            print(labels.unsafe_get(i))
        var prediction = model.predict(X)
        for i in range(prediction.size):
            print(prediction.unsafe_get(i))
        print(bitcast[DType.int64](model.score(X, y, sample_weight=sw.copy())))
        var transformed = model.transform(X)
        if soft:
            _emit(model.predict_proba(X))
            _emit(transformed[Values])
        else:
            ref labels = transformed[Codes]
            for i in range(labels.size):
                print(labels.unsafe_get(i))
        if scenario != 2:
            for name in model.get_feature_names_out():
                print(name)


def main() raises:
    if len(argv()) == 2:
        _fixture(String(argv()[1]))
    else:
        TestSuite.discover_tests[__functions_in_module()]().run()
