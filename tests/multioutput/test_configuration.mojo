"""Configuration updates and option validation through the four public wrappers."""
import numojo as nm
from moxie.base import clone
from moxie.model_selection import KFold
from moxie.multioutput import (
    ChainCV, ChainMethod, ClassifierChain, MultiOutputClassifier,
    MultiOutputRegressor, RegressorChain,
)
from std.testing import assert_equal, assert_false, assert_raises
from test_estimators import Nearest


def main() raises:
    var X = nm.zeros[DType.float64](nm.Shape(6, 1))
    var y = nm.zeros[DType.float64](nm.Shape(6, 2))
    var labels = nm.zeros[DType.int64](nm.Shape(6, 2))
    for i in range(6):
        X.unsafe_set(i, Float64(i))
        for j in range(2):
            var label = (i + j) % 2
            y.unsafe_set(i * 2 + j, Float64(label))
            labels.unsafe_set(i * 2 + j, Int64(label))

    var regression = MultiOutputRegressor(Nearest[DType.float64]())
    _ = regression.fit(X, y).set_params(n_jobs=Optional[Int](0))
    with assert_raises(contains="n_jobs == 0"):
        _ = regression.predict(X)
    with assert_raises(contains="n_jobs == 0"):
        _ = regression.score(X, y)

    var classification = MultiOutputClassifier(Nearest[DType.int64]())
    _ = classification.fit(X, labels).set_params(n_jobs=Optional[Int](0))
    with assert_raises(contains="n_jobs == 0"):
        _ = classification.predict(X)
    with assert_raises(contains="n_jobs == 0"):
        _ = classification.score(X, labels)
    assert_equal(len(classification.predict_proba(X)), 2)
    print("jobs_zero predict_and_score_reject_probabilities_available")

    var order = Optional(List[Int]([1, 0]))
    var cv = ChainCV(KFold(2))
    var regressor = RegressorChain(Nearest[DType.float64]())
    _ = regressor.fit(X, y).set_params(
        estimator=Nearest[DType.float64](), order=order.copy(),
        random_state=Optional[Int](7), cv=cv.copy(),
    )
    assert_equal(regressor.order_[0], 0)
    var reg_config = regressor.get_params()
    assert_equal(reg_config.random_state.or_else(-1), 7)
    assert_equal(reg_config.cv[KFold].n_splits, 2)
    var fresh = clone(regressor)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X, y)
    print("regression_order", fresh.order_[0], fresh.order_[1])
    _ = fresh.set_params(
        order=Optional[List[Int]](), random_state=Optional[Int](), cv=ChainCV(None),
    ).fit(X, y)
    var reset = fresh.get_params()
    assert_false(Bool(reset.order))
    assert_false(Bool(reset.random_state))
    assert_equal(reset.cv.isa[type_of(None)](), True)
    print("reset_order", fresh.order_[0], fresh.order_[1])

    var classifier = ClassifierChain(Nearest[DType.int64](), verbose=True)
    _ = classifier.set_params(verbose=False).fit(X, labels)
    _ = classifier.set_params(
        order=order^, chain_method=ChainMethod(String("predict_proba")), cv=cv^,
    )
    assert_equal(classifier.order_[0], 0)
    assert_equal(classifier.chain_method_, "predict")
    _ = classifier.fit(X, labels)
    print("classification_order", classifier.order_[0], classifier.order_[1])
    print("classification_method", classifier.chain_method_)
