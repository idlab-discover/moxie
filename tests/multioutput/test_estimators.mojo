"""Behavioral contracts using an exact native one-nearest-neighbor component."""
import numojo as nm
from numojo import NDArray, Shape
from std.math import isnan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import SupervisedEstimator, Predictor, ProbabilityPredictor, SupervisedScorer, WeightedSupervisedEstimator, IncrementalClassifier, IncrementalRegressor, WeightedIncrementalClassifier, clone
from moxie.base import ClassifierMixin, EstimatorTags, EstimatorTagsProvider, InputTags, get_tags
from moxie.multioutput._utils import ChainResponses
from moxie.utils._random import RandomState, check_random_state, seed_global_random_state
from moxie.compose import ColumnTable
from moxie.metadata_routing import FitMetadataRequestProvider, SampleWeightRequest
from moxie.multioutput import MultiOutputRegressor, MultiOutputClassifier, RegressorChain, ClassifierChain

def fit_from_parent[E: WeightedSupervisedEstimator & FitMetadataRequestProvider](
    mut estimator: E, X: E.Input, y: E.Target,
    metadata: Dict[String, NDArray[DType.float64]],
) raises:
    comptime assert E.SampleWeight == NDArray[DType.float64]
    var weights = estimator.get_metadata_routing().route(metadata)
    if weights and len(metadata) == 1:
        _ = estimator.fit(X, y, sample_weight=rebind[E.SampleWeight](weights.value()))
    elif len(metadata) == 0:
        _ = estimator.fit(X, y)
    else:
        raise Error("Unexpected parent fit metadata")


@fieldwise_init
struct Params(Copyable, Movable):
    var dummy: Int

struct Nearest[label: DType, dtype: DType = DType.float64, classifier: Bool = False](
    Copyable, SupervisedEstimator, Predictor, ProbabilityPredictor, SupervisedScorer,
    ClassifierMixin where label == DType.int64 or classifier,
    IncrementalClassifier where label == DType.int64,
    WeightedIncrementalClassifier where label == DType.int64,
    IncrementalRegressor where label == DType.float64,
):
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime Probabilities = NDArray[Self.dtype]
    comptime Classes = Self.Target
    comptime SampleWeight = NDArray[Self.dtype]
    comptime PartialFitWeight = Self.SampleWeight
    comptime Params = Params
    var x: Self.Input
    var y: Self.Target
    var fitted: Bool
    var weights: List[Scalar[Self.dtype]]

    def __init__(out self) raises:
        self.x = nm.zeros[Self.dtype](Shape(0, 0))
        self.y = nm.zeros[Self.label](Shape(0))
        self.fitted = False
        self.weights = []

    def get_params(self, deep: Bool = True) -> Self.Params:
        return Self.Params(0)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        pass
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return self.fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        if y.unsafe_get(0) <= Scalar[Self.label](-1000):
            raise Error(t"Test component rejected target {Int(y.unsafe_get(0))}")
        self.x = X.copy()
        self.y = y.copy()
        self.fitted = True
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var result = nm.zeros[Self.label](Shape(X.shape[0]))
        for i in range(X.shape[0]):
            var best = Float64(1e300)
            var winner = 0
            for k in range(self.x.shape[0]):
                var distance = Float64(0)
                for j in range(X.shape[1]):
                    var delta = X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1])) - self.x.unsafe_get(k * Int(self.x.strides[0]) + j * Int(self.x.strides[1]))
                    distance += Float64(delta) * Float64(delta)
                if distance < best:
                    best = distance
                    winner = k
            result.unsafe_set(i, self.y.unsafe_get(winner * Int(self.y.strides[0])))
        return result^

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        var pred = self.predict(X)
        var result = nm.zeros[Self.dtype](Shape(X.shape[0], 2))
        for i in range(X.shape[0]):
            result.unsafe_set(i * 2 + Int(pred.unsafe_get(i)), 1)
        return result^

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        raise Error("Test component does not implement standalone scoring")

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        if not self.fitted:
            _ = self.fit(X, y)
            return self
        var rows = self.x.shape[0] + X.shape[0]
        var joined = nm.zeros[Self.dtype](Shape(rows, X.shape[1]))
        var target = nm.zeros[Self.label](Shape(rows))
        for i in range(rows):
            if i < self.x.shape[0]:
                target.unsafe_set(i, self.y.unsafe_get(i))
                for j in range(X.shape[1]):
                    joined.unsafe_set(i * X.shape[1] + j, self.x.unsafe_get(i * X.shape[1] + j))
            else:
                var k = i - self.x.shape[0]
                target.unsafe_set(i, y.unsafe_get(k))
                for j in range(X.shape[1]):
                    joined.unsafe_set(i * X.shape[1] + j, X.unsafe_get(k * X.shape[1] + j))
        _ = self.fit(joined, target)
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, classes: Optional[Self.Classes] = None) raises -> ref[self] Self:
        _ = self.partial_fit(X, y)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self:
        _ = self.partial_fit(X, y, classes)
        self.weights = sample_weight.tolist()
        return self


def check_incremental_weight_conversion[dtype: DType](
    X: NDArray[DType.float64], labels: NDArray[DType.int64],
) raises:
    var model = MultiOutputClassifier[Nearest[DType.int64, dtype], dtype](
        Nearest[DType.int64, dtype](), n_jobs=2,
    )
    var features = X.astype[dtype]()
    _ = model.fit(features, labels)
    var weights = nm.full[DType.float64](Shape(8), Float64("nan"))
    for i in range(4):
        weights.unsafe_set(2 * i + 1, Float64(4 - i))
    var reversed_weights = weights.view_with_layout(Shape(4), nm.NDArrayStrides(-2), 7)
    _ = model.partial_fit(features, labels, sample_weight=reversed_weights)
    for component in model.estimators_:
        assert_equal(len(component.weights), 4)
        for i in range(4):
            assert_equal(component.weights[i], Scalar[dtype](i + 1))
    comptime if dtype == DType.float32:
        weights.unsafe_set(1, 1e100)
        with assert_raises(contains="finite in the component dtype"):
            _ = model.partial_fit(features, labels, sample_weight=reversed_weights)

@fieldwise_init
struct TwoFold[label: DType](ChainResponses):
    comptime Estimator = Nearest[Self.label]
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[Self.label]
    comptime Response = NDArray[DType.float64]

    def cross_val_response(self, estimator: Self.Estimator, X: Self.Input, y: Self.Target, method: String) raises -> Self.Response:
        if method != "predict" or X.shape[0] != 4:
            raise Error("Test provider supports two folds of four samples with predict only")
        var result = nm.zeros[DType.float64](Shape(4))
        for fold in range(2):
            var train = nm.zeros[DType.float64](Shape(2, X.shape[1]))
            var test = nm.zeros[DType.float64](Shape(2, X.shape[1]))
            var target = nm.zeros[Self.label](Shape(2))
            for i in range(2):
                var source = (1 - fold) * 2 + i
                target.unsafe_set(i, y.unsafe_get(source))
                for j in range(X.shape[1]):
                    train.unsafe_set(i * X.shape[1] + j, X.unsafe_get(source * X.shape[1] + j))
                    test.unsafe_set(i * X.shape[1] + j, X.unsafe_get((fold * 2 + i) * X.shape[1] + j))
            var model = clone(estimator)
            _ = model.fit(train, target)
            var prediction = model.predict(test)
            for i in range(2):
                result.unsafe_set(fold * 2 + i, Float64(prediction.unsafe_get(i)))
        return result^


struct WeightedMean(WeightedSupervisedEstimator, Predictor, FitMetadataRequestProvider):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[DType.float64]
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.Target
    comptime Params = Params
    var mean: Float64
    var fitted: Bool
    var _fit_request: SampleWeightRequest

    def __init__(out self) raises:
        self.mean = 0
        self.fitted = False
        self._fit_request = SampleWeightRequest()
        self._fit_request.set(True)
    def get_params(self, deep: Bool = True) -> Self.Params:
        return Params(0)
    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        pass
        return self

    def get_metadata_routing(self) -> SampleWeightRequest:
        return self._fit_request.copy()

    def __sklearn_clone__(self) raises -> Self:
        var fresh = Self()
        fresh._fit_request = self._fit_request.copy()
        return fresh^

    def __sklearn_is_fitted__(self) -> Bool:
        return self.fitted
    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        var weights = nm.ones[DType.float64](Shape(y.shape[0]))
        _ = self.fit(X, y, sample_weight=weights)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self:
        var terms = nm.zeros[DType.float64](Shape(y.shape[0]))
        for i in range(y.shape[0]):
            terms.unsafe_set(i, y.unsafe_get(i) * sample_weight.unsafe_get(i))
        self.mean = Float64(nm.sum(terms)) / Float64(nm.sum(sample_weight))
        self.fitted = True
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var result = nm.zeros[DType.float64](Shape(X.shape[0]))
        for i in range(X.shape[0]):
            result.unsafe_set(i, self.mean)
        return result^


def parity_matrix[dtype: DType](name: String, values: NDArray[dtype]) raises:
    var line = "PARITY " + name
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            line += " " + String(values.unsafe_get(i * Int(values.strides[0]) + j * Int(values.strides[1])))
    print(line)


def check_chain_random_streams(X: NDArray[DType.float64], table: ColumnTable[DType.float64]) raises:
    var labels = nm.zeros[DType.int64](Shape(4, 4))
    for row in range(4):
        for column in range(4):
            labels.unsafe_set(4 * row + column, Int64((row + column) % 2))
    var y = labels.astype[DType.float64]()
    var stream = RandomState(7)
    var control = stream.copy()
    var classifier = ClassifierChain(Nearest[DType.int64](), random_order=True, random_state=19, cv=2)
    var regressor = RegressorChain(Nearest[DType.float64](), random_order=True, cv=2)

    _ = classifier.fit(table, labels, random_state=stream)
    assert_equal(classifier.feature_names_in_.value()[0], "time")
    assert_equal(classifier.get_params().random_state.value(), 19)
    var first = control.permutation(4)
    for j in range(4):
        assert_equal(classifier.order_[j], Int(first.unsafe_get(j)))
    print("PARITY ClassifierChainStreamOrder", classifier.order_[0], classifier.order_[1],
          classifier.order_[2], classifier.order_[3])
    parity_matrix("ClassifierChainStreamLabels", classifier.predict(table))

    _ = regressor.fit(X, y, random_state=stream)
    var next = control.permutation(4)
    for j in range(4):
        assert_equal(regressor.order_[j], Int(next.unsafe_get(j)))
    print("PARITY RegressorChainStreamOrder", regressor.order_[0], regressor.order_[1],
          regressor.order_[2], regressor.order_[3])
    parity_matrix("RegressorChainStreamPredictions", regressor.predict(X))

    var weights = nm.arange[DType.float64](1, 5)
    var weighted = RegressorChain(WeightedMean(), random_order=True)
    _ = weighted.fit(table, y, random_state=stream, sample_weight=weights^)
    _ = control.permutation(4)
    parity_matrix("RegressorChainStreamWeighted", weighted.predict(table))

    var natural = ClassifierChain(Nearest[DType.int64]())
    _ = natural.fit(X, labels, random_state=stream)
    var malformed = nm.zeros[DType.int64](Shape(3, 4))
    with assert_raises(contains="targets must match sample count"):
        _ = classifier.fit(X, malformed, random_state=stream)
    var next_word = stream.next_uint32()
    assert_equal(next_word, control.next_uint32())
    print("PARITY ChainStreamNextWord", next_word)
    assert_equal(classifier.feature_names_in_.value()[0], "time")

    var cloned = clone(classifier)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = cloned.fit(X, labels)
    var seeded = RandomState(19)
    var seeded_order = seeded.permutation(4)
    for j in range(4):
        assert_equal(cloned.order_[j], Int(seeded_order.unsafe_get(j)))

    seed_global_random_state(7)
    _ = regressor.fit(X, y)
    for j in range(4):
        assert_equal(regressor.order_[j], Int(first.unsafe_get(j)))
    _ = regressor.fit(X, y)
    print("PARITY RegressorChainDefaultStreamOrder", regressor.order_[0], regressor.order_[1],
          regressor.order_[2], regressor.order_[3])
    for j in range(4):
        assert_equal(regressor.order_[j], Int(next.unsafe_get(j)))
    var global_rng = check_random_state()
    var global_control = RandomState(7)
    _ = global_control.permutation(4)
    _ = global_control.permutation(4)
    assert_equal(global_rng[].next_uint32(), global_control.next_uint32())


def check_mixed_tables(
    X: NDArray[DType.float64], query: NDArray[DType.float64],
    y: NDArray[DType.float64], labels: NDArray[DType.int64],
) raises:
    var train = ColumnTable(X, List[String](["time"]))
    train.add_numeric("count", nm.array[DType.int64]([0, 0, 8, 8], [4]), position=0)
    train.add_numeric("offset", nm.array[DType.float32]([0.5, 0.5, 0.5, 0.5], [4]))
    train.add_numeric("flag", nm.array[DType.bool]([False, True, False, True], [4]))
    var test = ColumnTable(query, List[String](["time"]))
    test.add_numeric("count", nm.array[DType.int64]([8, 0, 0], [3]), position=0)
    test.add_numeric("offset", nm.array[DType.float32]([0.5, 0.5, 0.5], [3]))
    test.add_numeric("flag", nm.array[DType.bool]([False, True, True], [3]))

    var reg = MultiOutputRegressor(Nearest[DType.float64]())
    var clf = MultiOutputClassifier(Nearest[DType.int64]())
    var rc = RegressorChain(Nearest[DType.float64](), order=List[Int]([1, 0]))
    var cc = ClassifierChain(Nearest[DType.int64](), order=List[Int]([1, 0]))
    _ = reg.fit(train, y)
    _ = clf.fit(train, labels)
    _ = rc.fit(train, y)
    _ = cc.fit(train, labels)
    assert_equal(reg.n_features_in_.value(), 4)
    assert_equal(reg.feature_names_in_.value(), List[String](["count", "time", "offset", "flag"]))
    ref fitted = reg.estimators_[0].x
    assert_equal(fitted.item(3, 0), 8.0)
    assert_equal(fitted.item(3, 1), 3.0)
    assert_equal(fitted.item(3, 2), 0.5)
    assert_equal(fitted.item(3, 3), 1.0)
    assert_equal(reg.score(train, y), 1.0)
    assert_equal(clf.score(train, labels), 1.0)
    assert_equal(rc.score(train, y), 1.0)
    assert_equal(cc.score(train, labels), 1.0)
    parity_matrix("MultiOutputRegressorMixed", reg.predict(test))
    parity_matrix("MultiOutputClassifierMixed", clf.predict(test))
    parity_matrix("RegressorChainMixed", rc.predict(test))
    parity_matrix("ClassifierChainMixed", cc.predict(test))
    parity_matrix("MultiOutputClassifierMixedProba", clf.predict_proba(test)[1])
    parity_matrix("ClassifierChainMixedProba", cc.predict_proba(test))

    var invalid = train.copy()
    invalid.add_strings("text", List[String](["a", "b", "c", "d"]))
    with assert_raises(contains="column 'text' requires numeric storage"):
        _ = reg.fit(invalid, y)
    assert_equal(reg.n_features_in_.value(), 4)
    assert_equal(reg.score(train, y), 1.0)
    var reordered = ColumnTable(query, List[String](["time"]))
    reordered.add_numeric("count", nm.array[DType.int64]([8, 0, 0], [3]))
    reordered.add_numeric("offset", nm.array[DType.float32]([0.5, 0.5, 0.5], [3]))
    reordered.add_numeric("flag", nm.array[DType.bool]([False, True, True], [3]))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = cc.predict(reordered)

    var inc_reg = clone(reg)
    var inc_clf = clone(clf)
    _ = inc_reg.partial_fit(train, y)
    _ = inc_clf.partial_fit(train, labels, clf.classes_.copy())
    _ = inc_reg.partial_fit(train, y)
    _ = inc_clf.partial_fit(train, labels)
    assert_equal(inc_reg.estimators_[0].x.shape, Shape(8, 4))
    assert_equal(inc_clf.estimators_[0].x.shape, Shape(8, 4))
    assert_equal(inc_reg.score(train, y), 1.0)
    assert_equal(inc_clf.score(train, labels), 1.0)


def check_tags[E: EstimatorTagsProvider](
    model: E, name: String, *, skip_test: Bool, fitted: Bool,
) raises:
    var tags = get_tags(model)
    assert_false(tags.input_tags.one_d_array)
    assert_true(tags.input_tags.two_d_array)
    assert_equal(tags._skip_test, skip_test)
    assert_true(Bool(tags.target_tags))
    var target = tags.target_tags.value()
    assert_true(target.required)
    assert_false(target.single_output)
    assert_true(target.multi_output)
    if not fitted:
        print(
            "PARITY", name + "Tags", Int(tags.input_tags.one_d_array),
            Int(tags.input_tags.two_d_array), Int(tags._skip_test),
            Int(target.required), Int(target.single_output), Int(target.multi_output),
        )
    assert_equal(model.__sklearn_is_fitted__(), fitted)


def check_one_column_targets(X: NDArray[DType.float64]) raises:
    var y = nm.ones[DType.float64](Shape(4, 1))
    var labels = nm.zeros[DType.int64](Shape(4, 1))
    var reg = MultiOutputRegressor(Nearest[DType.float64]())
    var rc = RegressorChain(Nearest[DType.float64]())
    var clf = MultiOutputClassifier(Nearest[DType.int64]())
    var cc = ClassifierChain(Nearest[DType.int64]())
    assert_equal(reg.fit(X, y).predict(X).shape, y.shape)
    assert_equal(rc.fit(X, y).predict(X).shape, y.shape)
    assert_equal(clf.fit(X, labels).predict(X).shape, labels.shape)
    assert_equal(cc.fit(X, labels).predict(X).shape, labels.shape)


def main() raises:
    var input_only = EstimatorTags(InputTags(one_d_array=True, two_d_array=False))
    assert_false(Bool(input_only.target_tags))
    var X = nm.zeros[DType.float64](Shape(4, 1))
    var y = nm.zeros[DType.float64](Shape(4, 2))
    var labels = nm.zeros[DType.int64](Shape(4, 2))
    for i in range(4):
        X.unsafe_set(i, Float64(i))
        y.unsafe_set(2 * i, Float64(i * 10))
        y.unsafe_set(2 * i + 1, Float64(3 - i))
        labels.unsafe_set(2 * i, Int64(i % 2))
        labels.unsafe_set(2 * i + 1, Int64((i // 2) % 2))
    check_one_column_targets(X)
    var names = List[String](["time"])
    var table = ColumnTable(X, names)
    names[0] = "wrong"
    var wrong_name = ColumnTable(X, names)
    check_chain_random_streams(X, table)
    var reg = MultiOutputRegressor(Nearest[DType.float64]())
    check_tags(reg, "MultiOutputRegressor", skip_test=False, fitted=False)
    with assert_raises():
        var unused = reg.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = reg.predict(table)
    _ = reg.fit(table, y)
    check_tags(reg, "MultiOutputRegressor", skip_test=False, fitted=True)
    assert_equal(reg.feature_names_in_.value()[0], "time")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = reg.score(wrong_name, y)
    assert_equal(reg.score(table, y), Float64(1))
    assert_equal(len(reg.estimators_), 2)
    var copy = clone(reg)
    assert_false(copy.__sklearn_is_fitted__())
    assert_false(Bool(copy.feature_names_in_))
    assert_true(reg.__sklearn_is_fitted__())
    var rc = RegressorChain(Nearest[DType.float64](), order=List[Int]( [1, 0] ))
    check_tags(rc, "RegressorChain", skip_test=False, fitted=False)
    _ = rc.fit(table, y)
    check_tags(rc, "RegressorChain", skip_test=False, fitted=True)
    assert_equal(rc.feature_names_in_.value()[0], "time")
    assert_equal(rc.score(table, y), Float64(1))
    assert_equal(rc.order_[0], 1)
    var pair = nm.zeros[DType.float64](Shape(4, 2))
    _ = rc.fit(ColumnTable(pair, List[String](["left", "right"])), y)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = rc.predict(ColumnTable(pair, List[String](["right", "left"])))
    _ = rc.fit(table, y)
    var clf = MultiOutputClassifier(Nearest[DType.int64]())
    check_tags(clf, "MultiOutputClassifier", skip_test=True, fitted=False)
    _ = clf.fit(table, labels)
    check_tags(clf, "MultiOutputClassifier", skip_test=True, fitted=True)
    assert_equal(clf.feature_names_in_.value()[0], "time")
    assert_equal(clf.score(table, labels), Float64(1))
    var probabilities = clf.predict_proba(X)
    assert_equal(len(probabilities), 2)
    assert_equal(probabilities[0].unsafe_get(0), Float64(1))
    var cc = ClassifierChain(Nearest[DType.int64](), order=List[Int]( [1, 0] ))
    check_tags(cc, "ClassifierChain", skip_test=True, fitted=False)
    _ = cc.fit(table, labels)
    check_tags(cc, "ClassifierChain", skip_test=True, fitted=True)
    assert_equal(cc.feature_names_in_.value()[0], "time")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = cc.predict_log_proba(wrong_name)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = clf.predict_proba(wrong_name)
    assert_equal(cc.score(table, labels), Float64(1))
    var proba = cc.predict_proba(X)
    for i in range(8):
        assert_equal(proba.unsafe_get(i), Float64(labels.unsafe_get(i)))
    var logs = cc.predict_log_proba(X)
    assert_equal(logs.unsafe_get(2), Float64(0))
    var bad = ClassifierChain(Nearest[DType.int64](), order=List[Int]( [0, 0] ))
    with assert_raises():
        _ = bad.fit(X, labels)
    var wrong = nm.zeros[DType.float64](Shape(4, 3))
    with assert_raises():
        var unused = reg.predict(wrong)
    with assert_raises():
        _ = reg.fit(wrong_name, nm.zeros[DType.float64](Shape(3, 2)))
    assert_equal(reg.feature_names_in_.value()[0], "time")
    _ = reg.fit(X, y)
    assert_false(Bool(reg.feature_names_in_))
    assert_equal(len(reg.estimators_), 2)
    var query = nm.zeros[DType.float64](Shape(3, 1))
    query.unsafe_set(0, 0.4)
    query.unsafe_set(1, 1.7)
    query.unsafe_set(2, 2.6)
    check_mixed_tables(X, query, y, labels)
    check_incremental_weight_conversion[DType.float32](X, labels)
    check_incremental_weight_conversion[DType.float64](X, labels)
    var named_query = ColumnTable(query, List[String](["time"]))
    var a = reg.predict(named_query)
    var b = rc.predict(named_query)
    var c = clf.predict(named_query)
    var d = cc.predict(named_query)
    var query_probabilities = clf.predict_proba(named_query)
    for j in range(len(query_probabilities)):
        parity_matrix("MultiOutputClassifierProba" + String(j), query_probabilities[j])
    parity_matrix("ClassifierChainProba", cc.predict_proba(named_query))
    parity_matrix("ClassifierChainLogProba", cc.predict_log_proba(named_query))
    print("PARITY MultiOutputRegressor", a.unsafe_get(0), a.unsafe_get(1), a.unsafe_get(2), a.unsafe_get(3), a.unsafe_get(4), a.unsafe_get(5))
    print("PARITY RegressorChain", b.unsafe_get(0), b.unsafe_get(1), b.unsafe_get(2), b.unsafe_get(3), b.unsafe_get(4), b.unsafe_get(5))
    print("PARITY MultiOutputClassifier", c.unsafe_get(0), c.unsafe_get(1), c.unsafe_get(2), c.unsafe_get(3), c.unsafe_get(4), c.unsafe_get(5))
    print("PARITY ClassifierChain", d.unsafe_get(0), d.unsafe_get(1), d.unsafe_get(2), d.unsafe_get(3), d.unsafe_get(4), d.unsafe_get(5))
    var cv_reg = RegressorChain(Nearest[DType.float64](), order=List[Int]([1, 0]), cv=5)
    _ = cv_reg.fit(table, y, cv=TwoFold[DType.float64]())
    assert_equal(cv_reg.get_params().cv[Int], 5)
    var narrow_targets = y.astype[DType.int32]()
    var narrow_chain = RegressorChain[Nearest[DType.int32], DType.float64, DType.int32](Nearest[DType.int32]())
    assert_equal(narrow_chain.fit(X, narrow_targets).predict(X).shape[1], 2)
    assert_equal(narrow_chain.fit(X, narrow_targets, cv=2).predict(X).shape[1], 2)
    # One output never requests CV responses, so rejection must come from the wrapper.
    var single_target = nm.zeros[DType.float64](Shape(4, 1))
    var invalid_response = RegressorChain(Nearest[DType.float64](), chain_method="predict_proba")
    with assert_raises():
        _ = invalid_response.fit(X, single_target)
    with assert_raises():
        _ = invalid_response.fit(X, single_target, cv=TwoFold[DType.float64]())
    assert_false(invalid_response.__sklearn_is_fitted__())
    var single_chain = RegressorChain(Nearest[DType.float64]())
    _ = single_chain.fit(X, single_target, cv=TwoFold[DType.float64]())
    assert_equal(single_chain.predict(X).shape[1], 1)
    var invalid_params = single_chain.get_params()
    invalid_params.chain_method = "predict_proba"
    _ = single_chain.set_params(invalid_params)
    with assert_raises():
        _ = single_chain.fit(X, y, cv=TwoFold[DType.float64]())
    assert_equal(len(single_chain.estimators_), 1)
    assert_equal(single_chain.chain_method_, "predict")
    assert_equal(single_chain.predict(X).shape[1], 1)
    var cv_clf = ClassifierChain(Nearest[DType.int64](), order=List[Int]([1, 0]))
    _ = cv_clf.fit(table, labels, cv=TwoFold[DType.int64]())
    var e = cv_reg.predict(named_query)
    var f = cv_clf.predict(named_query)
    print("PARITY RegressorChainCV", e.unsafe_get(0), e.unsafe_get(1), e.unsafe_get(2), e.unsafe_get(3), e.unsafe_get(4), e.unsafe_get(5))
    print("PARITY ClassifierChainCV", f.unsafe_get(0), f.unsafe_get(1), f.unsafe_get(2), f.unsafe_get(3), f.unsafe_get(4), f.unsafe_get(5))
    var inc = MultiOutputRegressor(Nearest[DType.float64]())
    _ = inc.partial_fit(table, y)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = inc.partial_fit(wrong_name, y)
    _ = inc.partial_fit(X, y)
    assert_equal(inc.feature_names_in_.value()[0], "time")
    assert_equal(inc.estimators_[0].x.shape[0], 8)
    assert_equal(inc.score(X, y), Float64(1))
    var inc_clf = MultiOutputClassifier(Nearest[DType.int64]())
    with assert_raises():
        _ = inc_clf.partial_fit(X, labels)
    _ = inc_clf.partial_fit(table, labels, clf.classes_.copy())
    _ = inc_clf.partial_fit(table, labels)
    assert_equal(inc_clf.feature_names_in_.value()[0], "time")
    assert_equal(inc_clf.estimators_[0].x.shape[0], 8)
    assert_equal(inc_clf.score(X, labels), Float64(1))
    var probability_chain = ClassifierChain(Nearest[DType.int64](), chain_method="predict_proba")
    _ = probability_chain.fit(X, labels)
    assert_equal(probability_chain.score(X, labels), Float64(1))
    parity_matrix("ClassifierChainProbabilityResponse", probability_chain.predict(query))
    parity_matrix("ClassifierChainProbabilityResponseProba", probability_chain.predict_proba(query))
    var preferences = List[String](["decision_function", "predict_proba", "predict"])
    var preferred = ClassifierChain(Nearest[DType.int64](), chain_method=preferences.copy())
    preferences[1] = "predict"
    _ = preferred.fit(X, labels)
    assert_equal(preferred.chain_method_, "predict_proba")
    var preferred_clone = clone(preferred)
    assert_false(preferred_clone.__sklearn_is_fitted__())
    assert_equal(preferred_clone.fit(X, labels).chain_method_, "predict_proba")
    var response_params = preferred.get_params()
    response_params.chain_method = List[String](["predict", "predict_proba"])
    assert_equal(preferred.get_params().chain_method[List[String]][1], "predict_proba")
    _ = preferred.set_params(response_params)
    assert_equal(preferred.chain_method_, "predict_proba")
    assert_equal(preferred.fit(X, labels).chain_method_, "predict")
    response_params.chain_method = List[String]()
    _ = preferred.set_params(response_params)
    with assert_raises(contains="preference list must not be empty"):
        _ = preferred.fit(X, labels)
    response_params.chain_method = List[String](["decision_function", "predict_log_proba"])
    _ = preferred.set_params(response_params)
    with assert_raises(contains="lacks all requested chain_method responses"):
        _ = preferred.fit(X, labels)
    assert_equal(preferred.chain_method_, "predict")
    assert_equal(preferred.score(X, labels), Float64(1))
    var random_a = ClassifierChain(Nearest[DType.int64](), random_order=True, random_state=7)
    var random_b = ClassifierChain(Nearest[DType.int64](), random_order=True, random_state=7)
    _ = random_a.fit(X, labels)
    _ = random_b.fit(X, labels)
    assert_equal(random_a.order_[0], random_b.order_[0])
    assert_equal(random_a.order_[1], random_b.order_[1])
    print("PARITY ClassifierChainRandomOrder", random_a.order_[0], random_a.order_[1])
    parity_matrix("ClassifierChainRandom", random_a.predict(query))
    var changed = y.copy()
    for i in range(4):
        changed.unsafe_set(2 * i, changed.unsafe_get(2 * i) + 1)
    assert_true(abs(reg.score(X, changed) - 0.996) < 1e-12)
    var weights = nm.ones[DType.float64](Shape(4))
    assert_true(abs(reg.score(table, changed, weights.copy()) - 0.996) < 1e-12)
    with assert_raises():
        var unused = clf.score(X, labels, weights.copy())
    var first_x = nm.zeros[DType.float64](Shape(1, 1))
    var first_y = nm.zeros[DType.float64](Shape(1, 2))
    assert_true(isnan(reg.score(first_x, first_y)))
    var constant = nm.ones[DType.float64](Shape(4, 2))
    var const_reg = MultiOutputRegressor(Nearest[DType.float64]())
    _ = const_reg.fit(X, constant)
    assert_equal(const_reg.score(X, constant), Float64(1))
    var zero = nm.zeros[DType.float64](Shape(4, 2))
    assert_equal(const_reg.score(X, zero), Float64(0))
    var X32 = nm.zeros[DType.float32](Shape(4, 1))
    var y32 = nm.zeros[DType.float32](Shape(4, 2))
    for i in range(4):
        X32.unsafe_set(i, Float32(i))
        y32.unsafe_set(2 * i, Float32(i))
        y32.unsafe_set(2 * i + 1, Float32(i * 2))
    var reg32 = MultiOutputRegressor[Nearest[DType.float32, DType.float32], DType.float32](Nearest[DType.float32, DType.float32]())
    _ = reg32.fit(X32, y32)
    assert_equal(reg32.score(X32, y32), Float64(1))
    var wide_labels = labels.copy()
    for i in range(8):
        wide_labels.unsafe_set(i, wide_labels.unsafe_get(i) + 9007199254740992)
    var wide = MultiOutputClassifier(Nearest[DType.int64]())
    _ = wide.fit(X, wide_labels)
    var wide_pred = wide.predict(X)
    for i in range(8):
        assert_equal(wide_pred.unsafe_get(i), wide_labels.unsafe_get(i))
    # joblib rejects n_jobs=0; every other value yields the serial result.
    var invalid_jobs = MultiOutputRegressor(Nearest[DType.float64](), n_jobs=0)
    with assert_raises(contains="n_jobs == 0 in Parallel has no meaning"):
        _ = invalid_jobs.fit(X, y)
    assert_false(invalid_jobs.__sklearn_is_fitted__())
    for jobs in [-1, 2]:
        var parallel = MultiOutputRegressor(Nearest[DType.float64](), n_jobs=jobs)
        var expected = reg.predict(query)
        var observed = parallel.fit(X, y).predict(query)
        for i in range(6):
            assert_equal(observed.unsafe_get(i), expected.unsafe_get(i))
        for j in range(2):
            for i in range(4):
                assert_equal(parallel.estimators_[j].y.unsafe_get(i), y.item(i, j))
        var parallel_inc = MultiOutputRegressor(Nearest[DType.float64](), n_jobs=jobs)
        _ = parallel_inc.partial_fit(X, y)
        _ = parallel_inc.partial_fit(X, y)
        var parallel_clf = MultiOutputClassifier(Nearest[DType.int64](), n_jobs=jobs)
        _ = parallel_clf.fit(X, labels)
        assert_equal(parallel_clf.score(X, labels), Float64(1))
        var parallel_inc_clf = clone(parallel_clf)
        _ = parallel_inc_clf.partial_fit(X, labels, clf.classes_.copy())
        _ = parallel_inc_clf.partial_fit(X, labels)
        for j in range(2):
            assert_equal(parallel_inc.estimators_[j].x.shape[0], 8)
            assert_equal(parallel_inc_clf.estimators_[j].x.shape[0], 8)
            for i in range(8):
                assert_equal(parallel_inc.estimators_[j].y.unsafe_get(i), y.item(i % 4, j))
                assert_equal(parallel_inc_clf.estimators_[j].y.unsafe_get(i), labels.item(i % 4, j))

    var invalid_columns = y.copy()
    invalid_columns.unsafe_set(0, -1000)
    invalid_columns.unsafe_set(1, -2000)
    var failed = MultiOutputRegressor(Nearest[DType.float64](), n_jobs=2)
    with assert_raises(contains="Test component rejected target -1000"):
        _ = failed.partial_fit(X, invalid_columns)
    assert_false(failed.__sklearn_is_fitted__())
    assert_equal(len(failed.estimators_), 0)
    _ = failed.fit(X, y)
    with assert_raises(contains="Test component rejected target -1000"):
        _ = failed.fit(X, invalid_columns)
    assert_equal(failed.score(X, y), Float64(1))
    var weighted = MultiOutputRegressor(WeightedMean())
    for i in range(4):
        weights.unsafe_set(i, Float64(i + 1))
    _ = weighted.fit(table, y, sample_weight=weights)
    var weighted_prediction = weighted.predict(X)
    assert_equal(weighted_prediction.unsafe_get(0), Float64(20))
    assert_equal(weighted_prediction.unsafe_get(1), Float64(1))
    var metadata = Dict[String, NDArray[DType.float64]]()
    _ = reg.fit(X, y, metadata=metadata)
    metadata["sample_weight"] = weights.copy()
    with assert_raises(contains="unexpected fit metadata"):
        _ = reg.fit(X, y, metadata=metadata)
    assert_equal(reg.score(X, y), Float64(1))
    var routed = weighted.fit(table, y, metadata=metadata).predict(named_query)
    parity_matrix("MultiOutputRegressorRoutedFit", routed)
    var weighted_chain = RegressorChain(WeightedMean(), cv=2)
    var chained = weighted_chain.fit(table, y, metadata=metadata).predict(named_query)
    parity_matrix("RegressorChainRoutedFit", chained)
    comptime assert not conforms_to(type_of(reg), FitMetadataRequestProvider)
    var parent_weights = Dict[String, NDArray[DType.float64]]()
    parent_weights["training_weights"] = weights.copy()
    var snapshot = weighted.get_metadata_routing()
    weighted.estimator._fit_request.set(String("training_weights"))
    assert_equal(snapshot.requested_name().value(), "sample_weight")
    var nested_regressor = clone(weighted)
    assert_false(nested_regressor.__sklearn_is_fitted__())
    fit_from_parent(nested_regressor, X, y, parent_weights)
    parity_matrix("MultiOutputRegressorParentFit", nested_regressor.predict(query))
    weighted_chain.estimator._fit_request.set(String("training_weights"))
    fit_from_parent(weighted_chain, X, y, parent_weights)
    parity_matrix("RegressorChainParentFit", weighted_chain.predict(query))
    print("PARITY MultiOutputRegressorScore", reg.score(table, changed))
    print("PARITY MultiOutputRegressorWeightedScore", reg.score(table, changed, weights.copy()))
    var changed_labels = labels.copy()
    changed_labels.unsafe_set(0, 1)
    changed_labels.unsafe_set(1, 1)
    print("PARITY MultiOutputClassifierScore", clf.score(table, changed_labels))
    print("PARITY ClassifierChainWeightedScore", cc.score(table, changed_labels, weights.copy()))
    parity_matrix("MultiOutputRegressorWeightedFit", weighted.predict(query))
    print("PASS: four estimators, clone, ordering, probabilities, validation, repeat fit")
