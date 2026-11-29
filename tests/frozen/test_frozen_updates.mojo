"""Synthetic probes for incremental delegation, cluster identity, and tags."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import (
    clone, IncrementalRegressor, IncrementalClassifier, IncrementalTransformer,
    ClusterIdentity, ClusterMixin, FitTransformer,
    EstimatorTags, EstimatorTagsProvider, InputTags, get_tags, is_clusterer,
)
from moxie.frozen import FrozenEstimator, is_clusterer as frozen_is_clusterer
from moxie.utils.validation import check_is_fitted


struct RegressorProbe(IncrementalRegressor):
    comptime Params = Int
    comptime Input = Int
    comptime Target = Int
    comptime Prediction = Int
    comptime SampleWeight = Int
    var state: Int

    def __init__(out self):
        self.state = 0

    def get_params(self, deep: Bool = True) raises -> Int:
        return 0

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Int,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return self.state != 0

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        raise Error("inner fit must not run")

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        if y < 0:
            raise Error("invalid target")
        self.state += X + y
        return self

    def predict(self, X: Int) raises -> Int:
        check_is_fitted(self)
        return self.state

    def score(self, X: Int, y: Int, sample_weight: Optional[Int] = None) raises -> Float64:
        raise Error("scoring outside probe scope")


struct ClassifierProbe(IncrementalClassifier):
    comptime Params = Int
    comptime Input = Int
    comptime Target = Int
    comptime Prediction = Int
    comptime SampleWeight = Int
    comptime Classes = Int
    var state: Int
    var classes_: Int

    def __init__(out self):
        self.state = 0
        self.classes_ = 0

    def get_params(self, deep: Bool = True) raises -> Int:
        return 0

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Int,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return self.classes_ != 0

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        raise Error("inner fit must not run")

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        ref[y_origin] y: Int,
        classes: Optional[Int] = None,
    ) raises -> ref[self] Self:
        if not self.classes_ and not classes:
            raise Error("classes required on first call")
        if classes:
            if self.classes_ and classes.value() != self.classes_:
                raise Error("classes changed")
            self.classes_ = classes.value()
        self.state += X + y
        return self

    def predict(self, X: Int) raises -> Int:
        check_is_fitted(self)
        return self.state

    def score(self, X: Int, y: Int, sample_weight: Optional[Int] = None) raises -> Float64:
        raise Error("scoring outside probe scope")


struct ClusterProbe(IncrementalTransformer, ClusterMixin, EstimatorTagsProvider):
    comptime Params = Int
    comptime Input = Int
    comptime Target = Int
    comptime Transformed = Int
    comptime Labels = Int
    var state: Int

    def __init__(out self):
        self.state = 0

    def get_params(self, deep: Bool = True) raises -> Int:
        return 0

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Int,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return self.state != 0

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(InputTags(one_d_array=True, two_d_array=False))

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        raise Error("inner fit must not run")

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Int,
        y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        if X < 0:
            raise Error("invalid input")
        self.state += X + (y.value() if y else 0)
        return self

    def transform(self, X: Int) raises -> Int:
        check_is_fitted(self)
        return self.state + X

    def fit_predict(mut self, X: Int, y: Optional[Int] = None) raises -> Int:
        raise Error("composite fit must not run")


def update[E: IncrementalRegressor](
    mut estimator: E, X: E.Input, y: E.Target
) raises:
    _ = estimator.partial_fit(X, y)


def main() raises:
    comptime assert conforms_to(FrozenEstimator[RegressorProbe], IncrementalRegressor)
    comptime assert conforms_to(FrozenEstimator[ClassifierProbe], IncrementalClassifier)
    comptime assert conforms_to(FrozenEstimator[ClusterProbe], IncrementalTransformer)
    comptime assert not conforms_to(FrozenEstimator[ClusterProbe], ClusterMixin)
    comptime assert conforms_to(FrozenEstimator[ClusterProbe], ClusterIdentity)
    comptime assert not conforms_to(FrozenEstimator[RegressorProbe], ClusterIdentity)
    comptime assert not conforms_to(FrozenEstimator[ClusterProbe], FitTransformer)
    comptime assert not conforms_to(
        FrozenEstimator[RegressorProbe], EstimatorTagsProvider
    )

    var regression = FrozenEstimator(RegressorProbe())
    var shared = clone(regression)
    var copied = regression.copy()
    var params = regression.get_params()
    with assert_raises(contains="NotFittedError"):
        _ = regression.fit(1, 2)
    update(regression, 2, 3)  # partial_fit may initialize an unfitted estimator
    check_is_fitted(shared)
    assert_equal(shared.predict(0), 5)
    assert_equal(copied.predict(0), 5)
    assert_equal(params.estimator().state, 5)
    print("regression_first", shared.predict(0))
    _ = regression.fit(999, 999)
    var nested = FrozenEstimator(shared.copy())
    _ = nested.partial_fit(3, 4)
    assert_equal(regression.predict(0), 12)
    print("regression_nested", regression.predict(0))
    with assert_raises(contains="invalid target"):
        _ = shared.partial_fit(1, -1)
    assert_equal(regression.predict(0), 12)
    var restored = FrozenEstimator[RegressorProbe](params)
    _ = regression.set_params(estimator=RegressorProbe())
    _ = regression.partial_fit(1, 1)
    assert_equal(restored.predict(0), 12)
    assert_equal(regression.predict(0), 2)
    print("regression_replaced", regression.predict(0))
    print("regression_old", restored.predict(0))
    _ = regression.set_params(params)
    assert_equal(regression.predict(0), 12)

    var classification = FrozenEstimator(ClassifierProbe())
    with assert_raises(contains="classes required"):
        _ = classification.partial_fit(1, 2)
    assert_false(classification.__sklearn_is_fitted__())
    _ = classification.partial_fit(1, 2, classes=Optional[Int](7))
    var classifier_clone = clone(classification)
    _ = classification.partial_fit(3, 4)
    assert_equal(classifier_clone.predict(0), 10)
    assert_equal(classifier_clone.estimator().classes_, 7)
    with assert_raises(contains="classes changed"):
        _ = classification.partial_fit(1, 2, Optional[Int](8))
    assert_equal(classification.predict(0), 10)
    assert_false(is_clusterer(classification))
    print("classifier_state", classifier_clone.predict(0))
    print("classifier_classes", classifier_clone.estimator().classes_)

    var cluster = FrozenEstimator(ClusterProbe())
    assert_true(is_clusterer(ClusterProbe()))
    assert_true(is_clusterer(cluster))
    assert_true(frozen_is_clusterer(cluster))
    var cluster_clone = clone(cluster)
    assert_false(cluster_clone.__sklearn_is_fitted__())
    assert_true(is_clusterer(cluster_clone))
    print("unfitted_cluster_clone_identity", Int(is_clusterer(cluster_clone)))
    assert_false(is_clusterer(RegressorProbe()))
    assert_false(is_clusterer(regression))
    var nested_cluster = FrozenEstimator(cluster.copy())
    var tags = get_tags(cluster)
    assert_true(tags.input_tags.one_d_array)
    assert_false(tags.input_tags.two_d_array)
    assert_true(tags._skip_test)
    assert_false(get_tags(cluster.estimator())._skip_test)
    print("tags_one_d_array", Int(tags.input_tags.one_d_array))
    print("tags_two_d_array", Int(tags.input_tags.two_d_array))
    print("tags_skip_test", Int(tags._skip_test))
    print("tags_child_skip_test", Int(get_tags(cluster.estimator())._skip_test))
    tags.input_tags.one_d_array = False
    tags._skip_test = False
    assert_true(get_tags(cluster).input_tags.one_d_array)
    assert_true(get_tags(cluster)._skip_test)
    assert_true(get_tags(nested_cluster).input_tags.one_d_array)
    assert_false(get_tags(nested_cluster).input_tags.two_d_array)
    assert_true(get_tags(clone(cluster))._skip_test)
    print("tags_nested_skip_test", Int(get_tags(nested_cluster)._skip_test))
    assert_true(is_clusterer(nested_cluster))
    assert_false(is_clusterer(nested))
    _ = cluster.partial_fit(3)
    _ = nested_cluster.partial_fit(4, Optional[Int](5))
    _ = cluster.fit(999)
    assert_equal(cluster.transform(0), 12)
    with assert_raises(contains="invalid input"):
        _ = cluster.partial_fit(-1)
    assert_equal(cluster.transform(0), 12)
    print("cluster_state", cluster.transform(0))
    print("cluster_identity", Int(is_clusterer(cluster)))
    print("nested_cluster_identity", Int(is_clusterer(nested_cluster)))
    print("regressor_identity", Int(is_clusterer(regression)))
