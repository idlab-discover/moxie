"""Exercise the assembled shared imports with unfitted and fitted estimators."""

from std.testing import assert_raises

from moxie.base import (
    BaseEstimator, clone, is_classifier, is_clusterer, is_outlier_detector,
    is_regressor,
)
from moxie.utils._random import RandomState, seed_global_random_state
from moxie.cluster import KMeans
from moxie.dummy import DummyClassifier, DummyRegressor
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import GaussianNBAdapter, SelfTrainingClassifier
from moxie.svm import OneClassSVM
from moxie.utils import check_is_fitted, check_random_state
from numojo import array


def kinds[E: BaseEstimator](label: String, estimator: E):
    print(
        label, Int(is_classifier(estimator)), Int(is_regressor(estimator)),
        Int(is_clusterer(estimator)), Int(is_outlier_detector(estimator)),
    )


def emit_fitted[E: BaseEstimator](
    label: String, estimator: E, msg: Optional[String] = None,
):
    try:
        check_is_fitted(estimator, msg=msg)
        print(label, "ok")
    except error:
        print(label, String(error))


def registry_kinds() raises:
    kinds("classifier", DummyClassifier())
    kinds("regressor", DummyRegressor())
    kinds("transformer", StandardScaler())
    kinds("clusterer", KMeans())
    kinds("outlier", OneClassSVM())
    kinds("frozen_outlier", FrozenEstimator(OneClassSVM()))
    kinds("frozen_clusterer", FrozenEstimator(KMeans()))
    kinds("classifier_pipeline", make_pipeline(StandardScaler(), DummyClassifier()))
    kinds("regressor_pipeline", make_pipeline(StandardScaler(), DummyRegressor()))
    kinds("cluster_pipeline", make_pipeline(StandardScaler(), KMeans()))
    var tail = make_pipeline(StandardScaler(), DummyClassifier())
    kinds("nested_classifier_pipeline", make_pipeline(StandardScaler(), tail^))
    var adapter = GaussianNBAdapter(GaussianNB())
    kinds("self_training", SelfTrainingClassifier[type_of(adapter)](adapter^))


def fitted_messages() raises:
    var model = DummyRegressor()
    var X = array[DType.float64]([0.0, 1.0], [2, 1])
    var y = array[DType.float64]([1.0, 2.0], [2])
    emit_fitted("unfitted", model)
    emit_fitted("custom", model, String("Fit %(name)s before using %(name)s."))
    emit_fitted("empty_custom", model, String(""))
    _ = model.fit(X, y)
    kinds("fitted_regressor", model)
    emit_fitted("fitted", model, String("Fit %(name)s first."))
    emit_fitted("cloned", clone(model))


def random_streams() raises:
    for _ in range(2):
        with check_random_state(42) as rng:
            print("seed", rng[].randint(1000), rng[].randint(1000))
    with check_random_state(Optional[Int](42)) as rng:
        print("optional_seed", rng[].randint(1000), rng[].randint(1000))

    var state = RandomState(42)
    print("borrowed_first", state.randint(1000))
    with check_random_state(state) as rng:
        print("borrowed_draw", rng[].randint(1000))
    print("borrowed_after", state.randint(1000))

    seed_global_random_state(42)
    with check_random_state() as rng:
        print("default_draw", rng[].randint(1000))
        with assert_raises():
            _ = check_random_state()
    with check_random_state(None) as rng:
        print("none_draw", rng[].randint(1000))
    with check_random_state(Optional[Int]()) as rng:
        print("optional_none", rng[].randint(1000))
    for seed in [-1, 4294967296]:
        with assert_raises():
            _ = check_random_state(seed)


def main() raises:
    registry_kinds()
    fitted_messages()
    random_streams()
