from std.math import isnan
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from std.utils import Variant

from numojo import Item, NDArray, Shape, Strides, zeros
from moxie.utils.multiclass import StringTarget, encode_column
from moxie.base import (
    ClassifierClasses,
    DecisionFunction,
    ProbabilityPredictor,
    clone,
)
from moxie.compose import ColumnTable
from moxie.ensemble import BaggingClassifier
from moxie.metrics import accuracy_score
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import ExtraTreeClassifier


def test_fit_refit_clone_and_errors() raises:
    var X = zeros[DType.float64](Shape(16, 2))
    var y = zeros[DType.int64](Shape(16, 1))
    for i in range(16):
        X[Item(i, 0)] = Float64(i)
        X[Item(i, 1)] = Float64(i % 5)
        y[Item(i, 0)] = -7 if i < 8 else 12
    var model = BaggingClassifier[label_dtype=DType.int64](
        n_estimators=3, random_state=13
    )
    with assert_raises(contains="NotFittedError: This BaggingClassifier instance is not fitted yet."):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError: This BaggingClassifier instance is not fitted yet."):
        _ = model.estimators_samples_()
    with assert_raises(contains="NotFittedError: This BaggingClassifier instance is not fitted yet."):
        _ = model.classes_()
    assert_false(conforms_to(type_of(model), DecisionFunction))
    var named = ColumnTable(X, ["first", "second"])
    var renamed = ColumnTable(X, ["second", "first"])
    _ = model.fit(named, y)
    assert_equal(model.predict(X).ndim, 1)
    assert_equal(model.predict_proba(X).shape, Shape(16, 2))
    assert_equal(model.classes_()[Item(0)], -7)
    assert_equal(model.classes_()[Item(1)], 12)
    assert_equal(model[-1].n_features_in_, 2)
    assert_equal(model.feature_names_in_.value()[0], "first")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.predict(renamed)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [16, 2]"):
        _ = model.fit(X, zeros[DType.int64](Shape(2)))
    with assert_raises(contains="single classification target"):
        _ = model.fit(X, zeros[DType.int64](Shape(16, 2)))
    with assert_raises(contains="ValueError: X has 3 features, but BaggingClassifier is expecting 2 features as input."):
        _ = model.predict(zeros[DType.float64](Shape(2, 3)))
    var fitted = model.copy()
    var unfitted = clone(model)
    assert_false(unfitted.__sklearn_is_fitted__())
    assert_equal(unfitted.get_params().n_estimators, 3)
    _ = model.set_params(n_estimators=2, max_features=Variant[Int, Float64](1))
    _ = model.fit(X, zeros[DType.int64](Shape(16)))
    assert_equal(len(model), 2)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model[0].n_features_in_, 1)
    assert_equal(model.classes_()[Item(0)], 0)
    assert_equal(fitted.classes_()[Item(0)], -7)
    assert_equal(len(fitted), 3)


def test_warm_start_validation_preserves_fitted_members() raises:
    var X = zeros[DType.float64](Shape(12, 2))
    var y = zeros[DType.float64](Shape(12))
    var model = BaggingClassifier(
        n_estimators=2, random_state=23, warm_start=True
    )
    _ = model.fit(X, y).fit(X, y)
    assert_equal(len(model), 2)
    assert_equal(len(model.warnings_), 1)
    _ = model.set_params(n_estimators=1)
    with assert_raises(contains="warm_start"):
        _ = model.fit(X, y)
    _ = model.set_params(n_estimators=3, oob_score=True)
    with assert_raises(contains="warm_start=False"):
        _ = model.fit(X, y)
    _ = model.set_params(oob_score=False)
    y[Item(0)] = 1
    with assert_raises(contains="same classes"):
        _ = model.fit(X, y)
    y[Item(0)] = 0.5
    with assert_raises(contains="continuous"):
        _ = model.fit(X, y)
    assert_equal(model.predict(X)[Item(0)], 0.0)
    assert_equal(len(model), 2)


def test_string_extra_tree_strided_float32_pipeline() raises:
    var backing = zeros[DType.float32](Shape(20, 4))
    var labels = List[String]()
    for i in range(20):
        backing[Item(i, 3)] = Float32(i)
        backing[Item(i, 1)] = Float32(i % 7)
        labels.append("zebra" if i < 10 else "ant")
    var X = backing.view_with_layout(Shape(20, 2), Strides(4, -2), 3)
    var y = StringTarget(labels)
    var tree = ExtraTreeClassifier[string_labels=True]()
    var model = BaggingClassifier[
        DType.float32, string_labels=True, E=type_of(tree)
    ](
        tree,
        n_estimators=13,
        random_state=9,
    )
    var settings = model.get_params()
    settings.bootstrap_features = True
    _ = model.set_params(settings).fit(X, y)
    assert_equal(model.classes_().get(0), "ant")
    assert_equal(model.predict(X).rows(), 20)
    settings.bootstrap_features = False
    _ = model.set_params(settings)
    var pipe = make_pipeline(StandardScaler[DType.float32](), model^)
    _ = pipe.fit(X, y)
    assert_equal(pipe.predict(X).rows(), 20)
    assert_true(pipe.score(X, y) > 0.8)


@fieldwise_init
struct _PriorParams(ImplicitlyCopyable):
    pass


struct _UnweightedPrior(ClassifierClasses, Copyable, ProbabilityPredictor):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[DType.int64]
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.Input
    comptime Probabilities = Self.Input
    comptime Params = _PriorParams

    var classes: Self.Target
    var counts: Self.Target
    var labels_seen: Int

    def __init__(out self) raises:
        self.classes = Self.Target(Shape(0))
        self.counts = Self.Target(Shape(0))
        self.labels_seen = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params()

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[
        self
    ] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var encoded = encode_column(y)
        self.classes = encoded.classes.copy()
        self.counts = encoded.index.counts.copy()
        self.labels_seen = y.size
        return self

    def __sklearn_is_fitted__(self) -> Bool:
        return self.labels_seen > 0

    def get_classes(self) raises -> Self.Target:
        return self.classes.copy()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        var result = Self.Probabilities(Shape(X.shape[0], self.classes.size))
        for i in range(X.shape[0]):
            for c in range(self.classes.size):
                result[Item(i, c)] = Float64(self.counts[Item(c)]) / Float64(
                    self.labels_seen
                )
        return result^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var label = self.classes[Item(0)]
        var count = self.counts[Item(0)]
        for c in range(1, self.classes.size):
            if self.counts[Item(c)] > count:
                count = self.counts[Item(c)]
                label = self.classes[Item(c)]
        var result = Self.Prediction(Shape(X.shape[0]))
        for i in range(X.shape[0]):
            result[Item(i)] = label
        return result^

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)


def test_unweighted_member_missing_class_columns_and_weight_snapshot() raises:
    var X = zeros[DType.float64](Shape(12, 2))
    var y = zeros[DType.int64](Shape(12))
    var weights = zeros[DType.float64](Shape(12))
    for row in range(12):
        y[Item(row)] = -8 if row < 6 else 40
    weights[Item(7)] = 1
    var model = BaggingClassifier[label_dtype=DType.int64, E=_UnweightedPrior](
        _UnweightedPrior(),
        n_estimators=2,
        random_state=13,
        max_samples=5,
        max_features=1,
        oob_score=True,
    )
    _ = model.fit(X, y, sample_weight=weights)
    weights[Item(7)] = 0
    weights[Item(3)] = 1
    assert_equal(model[0].labels_seen, 5)
    assert_equal(model[0].get_classes().size, 1)
    assert_equal(model.estimators_samples_()[0][Item(4)], 7)
    assert_equal(model.classes_()[Item(0)], -8)
    assert_equal(model.predict(X)[Item(11)], 40)
    var proba = model.predict_proba(X)
    assert_almost_equal(proba[Item(11, 0)], 0.0)
    assert_almost_equal(proba[Item(11, 1)], 1.0)
    ref oob = model.oob_decision_function_.value()
    assert_almost_equal(oob[Item(11, 1)], 1.0)
    assert_true(isnan(oob[Item(7, 1)]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
